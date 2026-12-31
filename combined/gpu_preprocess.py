"""Preprocesamiento compartido en GPU (LetterBox + BGR->RGB + normalización) para lotes YOLO/TensorRT.

Sube cada micro-lote de frames BGR `uint8` a VRAM una sola vez y genera tensores NCHW
con geometría LetterBox idéntica a Ultralytics (0.0% pérdida de precisión), eliminando
el preprocesamiento CPU duplicado entre los modelos de balón, jugadores y homografía.
"""

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LetterboxMeta:
    """Parámetros geométricos exactos para revertir coordenadas tensor -> frame original."""

    orig_w: int
    orig_h: int
    net_w: int
    net_h: int
    gain: float
    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int


def normalize_imgsz_hw(imgsz: int | tuple[int, int]) -> tuple[int, int]:
    """Convierte `imgsz` escalar o tupla en `(net_h, net_w)`."""
    if isinstance(imgsz, (tuple, list)):
        return int(imgsz[0]), int(imgsz[1])
    s = int(imgsz)
    return s, s


def compute_letterbox_meta(orig_w: int, orig_h: int, imgsz: int | tuple[int, int]) -> LetterboxMeta:
    """Calcula escala y padding idénticos a `ultralytics.data.augment.LetterBox`."""
    net_h, net_w = normalize_imgsz_hw(imgsz)
    gain = min(net_h / float(max(orig_h, 1)), net_w / float(max(orig_w, 1)))
    new_w = int(round(orig_w * gain))
    new_h = int(round(orig_h * gain))
    dw = (net_w - new_w) / 2.0
    dh = (net_h - new_h) / 2.0
    pad_left = int(round(dw - 0.1))
    pad_right = int(round(dw + 0.1))
    pad_top = int(round(dh - 0.1))
    pad_bottom = int(round(dh + 0.1))
    return LetterboxMeta(
        orig_w=orig_w,
        orig_h=orig_h,
        net_w=net_w,
        net_h=net_h,
        gain=gain,
        pad_left=pad_left,
        pad_right=pad_right,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
    )


def build_shared_gpu_tensors(
    frames_bgr: Sequence[np.ndarray],
    unique_sizes: Sequence[tuple[int, int]],
    device: Any,
) -> dict[tuple[int, int], tuple[torch.Tensor, LetterboxMeta]]:
    """
    Sube `frames_bgr` una sola vez a `device` (CUDA) y construye un tensor `(B, 3, H, W)`
    float32 normalizado [0, 1] por cada tamaño único requerido por los modelos.
    """
    arr = np.stack(frames_bgr, axis=0)  # (B, H, W, 3) uint8
    orig_h, orig_w = int(arr.shape[1]), int(arr.shape[2])
    torch_dev = torch.device(f"cuda:{device}" if isinstance(device, int) else str(device))

    # 1 sola transferencia H2D en uint8 (4x menos ancho de banda PCIe que float32)
    t_uint8 = torch.from_numpy(arr)
    if torch_dev.type == "cuda":
        t_uint8 = t_uint8.pin_memory().to(device=torch_dev, non_blocking=True)
    else:
        t_uint8 = t_uint8.to(device=torch_dev)

    # BGR -> RGB, NHWC -> NCHW, normalización [0, 1] en GPU
    base_rgb = t_uint8[..., [2, 1, 0]].permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
    del t_uint8

    out: dict[tuple[int, int], tuple[torch.Tensor, LetterboxMeta]] = {}
    for net_h, net_w in set(unique_sizes):
        meta = compute_letterbox_meta(orig_w, orig_h, (net_h, net_w))
        new_h = net_h - meta.pad_top - meta.pad_bottom
        new_w = net_w - meta.pad_left - meta.pad_right
        if new_h != orig_h or new_w != orig_w:
            resized = F.interpolate(base_rgb, size=(new_h, new_w), mode="bilinear", align_corners=False)
        else:
            resized = base_rgb
        if meta.pad_top or meta.pad_bottom or meta.pad_left or meta.pad_right:
            padded = F.pad(
                resized,
                (meta.pad_left, meta.pad_right, meta.pad_top, meta.pad_bottom),
                mode="constant",
                value=114.0 / 255.0,
            )
        else:
            padded = resized
        out[(net_h, net_w)] = (padded, meta)
    return out


def unscale_boxes_xyxy(xyxy: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Revierte cajas `(N, 4)` desde espacio letterbox `(net_w, net_h)` a `(orig_w, orig_h)`."""
    if len(xyxy) == 0:
        return xyxy
    out = xyxy.astype(np.float32, copy=True)
    inv_g = 1.0 / meta.gain
    out[:, 0] = np.clip((out[:, 0] - meta.pad_left) * inv_g, 0.0, float(meta.orig_w))
    out[:, 2] = np.clip((out[:, 2] - meta.pad_left) * inv_g, 0.0, float(meta.orig_w))
    out[:, 1] = np.clip((out[:, 1] - meta.pad_top) * inv_g, 0.0, float(meta.orig_h))
    out[:, 3] = np.clip((out[:, 3] - meta.pad_top) * inv_g, 0.0, float(meta.orig_h))
    return out


def unscale_keypoints_xy(xy: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Revierte keypoints `(K, 2)` desde espacio letterbox `(net_w, net_h)` a `(orig_w, orig_h)`."""
    if len(xy) == 0:
        return xy
    out = xy.astype(np.float32, copy=True)
    inv_g = 1.0 / meta.gain
    nonzero = (out[:, 0] != 0.0) | (out[:, 1] != 0.0)
    out[nonzero, 0] = (out[nonzero, 0] - meta.pad_left) * inv_g
    out[nonzero, 1] = (out[nonzero, 1] - meta.pad_top) * inv_g
    return out


def is_cuda_device(device: Any) -> bool:
    """Retorna True si `device` apunta a una GPU CUDA disponible en PyTorch."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device, int):
        return True
    s = str(device).strip().lower()
    return s.isdigit() or s.startswith("cuda")
