"""Orquestador del pipeline combinado de 3 modelos (balón, jugadores, homografía) en plano 2D.

Arquitectura modular:
- `combined.io`: carga/exportación de CSVs.
- `combined.aerial_physics`: detección y aplanamiento de parábolas aéreas del balón.
- `combined.smoothing`: suavizado bidireccional Savitzky-Golay de trayectorias 2D de jugadores.
- `combined.renderer`: dibujo de cancha táctica 2D y anotación broadcast.
"""

import argparse
import copy
import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO

from ball.postprocess import run_ball_postprocess
from combined.aerial_physics import flatten_ball_for_2d, project_px_to_m
from combined.gpu_preprocess import (
    LetterboxMeta,
    build_shared_gpu_tensors,
    is_cuda_device,
    normalize_imgsz_hw,
    unscale_boxes_xyxy,
    unscale_keypoints_xy,
)
from combined.io import export_ptz_homography_csvs, load_ball_csv, load_players_csv
from combined.json_exporter import export_tracking_and_metadata_json
from combined.renderer import annotate_left_panel_sv, draw_pitch_2d, draw_pitch_lines_2d
from combined.smoothing import smooth_player_2d_tracks
from common.config_loader import load_config, parse_imgsz
from common.video_reader import ThreadedOpenCVReader
from events.camera_context import CameraContext, save_camera_context
from events.config import EventDetectionConfig
from events.pipeline import run_event_detection_from_memory
from homography.config import HomographyConfig
from homography.geometry import (
    ViewTransformer,
    pitch_polylines,
    project_h,
    solve_homography_two_pass,
)
from homography.infer import (
    SECONDARY_KPT_IDS,
    ThreadedVideoWriter,
    _extract_first_keypoints,
    infer_model_format,
    resolve_execution_device,
)
from homography.pitch_config import CONFIG, MODEL_KEYPOINT_LABELS, MODEL_VERTICES
from homography.ptz_pipeline import FrameKeypointDetections, solve_ptz_homography_sequence
from homography.shot_cut import FrameSignature, ShotSegment, compute_frame_signature
from homography.stabilizer import OpticalFlowEMAStabilizer
from homography.visualizer import ExpandedPerspectiveRenderer
from player.postprocess import run_player_postprocess
from player.team_classifier import fit_team_classifier_from_samples, fit_team_classifier_from_video


def _read_engine_metadata(model_path: str) -> dict[str, Any]:
    """Lee el JSON de metadatos embebido por Ultralytics en la cabecera de un `.engine`."""
    p = Path(model_path)
    if not p.is_file() or p.suffix.lower() != ".engine":
        return {}
    try:
        with open(p, "rb") as f:
            raw_len = f.read(4)
            if len(raw_len) < 4:
                return {}
            meta_len = int.from_bytes(raw_len, byteorder="little", signed=False)
            if not (2 <= meta_len <= 1_048_576):
                return {}
            meta = json.loads(f.read(meta_len).decode("utf-8"))
            return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _extract_boxes_fast(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrae (xyxy, cls, conf) directo de Ultralytics Results sin instanciar `sv.Detections`."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
        )
    xyxy = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
    cls_arr = boxes.cls.detach().cpu().numpy().astype(np.int32) if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls, dtype=np.int32)
    conf_arr = boxes.conf.detach().cpu().numpy().astype(np.float32) if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf, dtype=np.float32)
    return xyxy, cls_arr, conf_arr


def _predict_batch_safe(
    model: Any,
    frames: list[np.ndarray],
    *,
    imgsz: int | tuple[int, int],
    conf: float,
    device: Any,
    batch_size: int,
    pad_static_batch: bool,
    **kwargs: Any,
) -> list[Any]:
    """Ejecuta inferencia en micro-lote con padding automático para motores TensorRT de batch estático."""
    n_real = len(frames)
    if n_real == 0:
        return []
    if batch_size <= 1:
        return [
            model(f, imgsz=imgsz, conf=conf, device=device, verbose=False, **kwargs)[0]
            for f in frames
        ]
    out: list[Any] = []
    for start in range(0, n_real, batch_size):
        chunk = frames[start : start + batch_size]
        chunk_real = len(chunk)
        batch_in = chunk + [chunk[-1]] * (batch_size - chunk_real) if (pad_static_batch and chunk_real < batch_size) else chunk
        results = model.predict(
            batch_in,
            imgsz=imgsz,
            conf=conf,
            device=device,
            batch=len(batch_in),
            verbose=False,
            **kwargs,
        )
        out.extend(results[:chunk_real])
    return out


def _predict_tensor_batch_safe(
    model: Any,
    tensor_bchw: torch.Tensor,
    *,
    imgsz: int | tuple[int, int],
    conf: float,
    device: Any,
    batch_size: int,
    pad_static_batch: bool,
    **kwargs: Any,
) -> list[Any]:
    """Ejecuta inferencia directa desde tensor CUDA `(B, 3, H, W)` omitiendo preprocesamiento CPU."""
    n_real = int(tensor_bchw.shape[0])
    if n_real == 0:
        return []
    step = max(1, int(batch_size))
    out: list[Any] = []
    for start in range(0, n_real, step):
        chunk = tensor_bchw[start : start + step]
        chunk_real = int(chunk.shape[0])
        if pad_static_batch and chunk_real < step:
            pad_n = step - chunk_real
            batch_in = torch.cat([chunk, chunk[-1:].expand(pad_n, -1, -1, -1)], dim=0)
        else:
            batch_in = chunk
        results = model.predict(
            batch_in,
            imgsz=imgsz,
            conf=conf,
            device=device,
            batch=int(batch_in.shape[0]),
            verbose=False,
            **kwargs,
        )
        out.extend(results[:chunk_real])
    return out


def run_combined_2d_pipeline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta los 3 módulos con sus propios umbrales y proyecta jugadores + balón en el plano 2D."""
    video_path = str(cfg["video"])
    base_out = Path(cfg.get("base_output_dir", cfg.get("output_dir", "outputs")))
    combined_dir = Path(cfg["task_output_dir"])
    combined_dir.mkdir(parents=True, exist_ok=True)

    ball_dir = base_out / "ball"
    player_dir = base_out / "player"
    homo_dir = base_out / "homography"
    for d in (ball_dir, player_dir, homo_dir):
        d.mkdir(parents=True, exist_ok=True)

    inf_cfg = cfg.get("inference", {})
    ball_cfg = cfg.get("ball", {})
    player_cfg = cfg.get("player", {})
    homo_cfg = cfg.get("homography", {})

    global_imgsz = parse_imgsz(inf_cfg.get("imgsz", 1280))
    global_conf = float(inf_cfg.get("conf", 0.25))
    batch_size = max(1, int(inf_cfg.get("batch_size", 1)))
    max_frames = inf_cfg.get("max_frames")
    if max_frames is not None and int(max_frames) < 0:
        max_frames = None
    stride = max(1, int(inf_cfg.get("frame_stride", 1)))
    log_interval = max(1, int(inf_cfg.get("log_interval", 50)))

    ball_imgsz = parse_imgsz(ball_cfg.get("imgsz", global_imgsz))
    ball_conf = float(ball_cfg.get("conf", global_conf))
    ball_class_id = int(ball_cfg.get("class_id", 0))
    ball_batch_size = max(1, int(ball_cfg.get("batch_size", batch_size)))

    player_imgsz = parse_imgsz(player_cfg.get("imgsz", global_imgsz))
    player_conf = float(player_cfg.get("conf", global_conf))
    player_classes = player_cfg.get("classes")
    player_exclude = {int(c) for c in player_cfg.get("exclude_classes", [0])}
    player_batch_size = max(1, int(player_cfg.get("batch_size", batch_size)))

    homo_imgsz = parse_imgsz(homo_cfg.get("imgsz", global_imgsz))
    homo_conf = float(homo_cfg.get("conf", 0.5))
    kpt_conf_thresh = float(homo_cfg.get("kpt_conf", homo_conf))
    homo_yolo_stride = max(1, int(homo_cfg.get("yolo_stride", 3)))
    homo_batch_size = max(1, int(homo_cfg.get("batch_size", 1)))
    border_margin_px = float(homo_cfg.get("border_margin_px", 10.0))
    gating_radius_px = float(homo_cfg.get("gating_radius_px", 90.0))
    ransac_thresh_px = float(homo_cfg.get("ransac_thresh_px", 8.0))
    pass2_primary_thresh_px = float(homo_cfg.get("pass2_primary_thresh_px", 10.0))
    pass2_secondary_thresh_px = float(homo_cfg.get("pass2_secondary_thresh_px", 6.0))
    max_ema_alpha = float(homo_cfg.get("max_ema_alpha", 0.45))
    max_consecutive_misses = int(homo_cfg.get("max_consecutive_misses", 15))

    models_cfg = cfg["models"]
    explicit_fmt = cfg.get("model_format")
    req_device = cfg.get("device", 0)
    ball_fmt = infer_model_format(str(models_cfg["ball"]), explicit_fmt)
    player_fmt = infer_model_format(str(models_cfg["player"]), explicit_fmt)
    homo_fmt = infer_model_format(str(models_cfg["homography"]), explicit_fmt)
    ball_device = resolve_execution_device(req_device, ball_fmt)
    player_device = resolve_execution_device(req_device, player_fmt)
    homo_device = resolve_execution_device(req_device, homo_fmt)
    ball_pad_static = ball_fmt == "engine"
    player_pad_static = player_fmt == "engine"
    homo_pad_static = homo_fmt == "engine"

    # Auto-detectar batch e imgsz nativos desde la cabecera de cada `.engine` (evita padding 1->16 por frame)
    for tag, m_path, is_eng in (
        ("ball", str(models_cfg["ball"]), ball_pad_static),
        ("player", str(models_cfg["player"]), player_pad_static),
        ("homo", str(models_cfg["homography"]), homo_pad_static),
    ):
        if not is_eng:
            continue
        meta = _read_engine_metadata(m_path)
        eng_batch = meta.get("batch")
        eng_imgsz = meta.get("imgsz")
        if isinstance(eng_batch, int) and eng_batch > 1:
            if tag == "ball":
                ball_batch_size = eng_batch
            elif tag == "player":
                player_batch_size = eng_batch
            else:
                homo_batch_size = eng_batch
        if eng_imgsz is not None:
            parsed_sz = parse_imgsz(eng_imgsz)
            if tag == "ball":
                ball_imgsz = parsed_sz
            elif tag == "player":
                player_imgsz = parsed_sz
            else:
                homo_imgsz = parsed_sz

    print(
        f"[COMBINED] Umbrales -> "
        f"Ball(imgsz={ball_imgsz}, conf={ball_conf:.2f}, batch={ball_batch_size}) | "
        f"Player(imgsz={player_imgsz}, conf={player_conf:.2f}, batch={player_batch_size}) | "
        f"Homography(imgsz={homo_imgsz}, conf={homo_conf:.2f}, kpt_conf={kpt_conf_thresh:.2f}, yolo_stride={homo_yolo_stride}, batch={homo_batch_size})",
        flush=True,
    )

    ball_model = YOLO(models_cfg["ball"], task="detect")
    player_model = YOLO(models_cfg["player"], task="detect")
    homo_model = YOLO(models_cfg["homography"], task="pose")

    video_info = sv.VideoInfo.from_video_path(video_path)
    fw, fh = video_info.width, video_info.height
    total_frames = (
        min(video_info.total_frames, max_frames)
        if (max_frames and video_info.total_frames)
        else (max_frames or video_info.total_frames)
    )

    h_cfg = HomographyConfig.from_dict(cfg)
    use_ptz = h_cfg.method == "ptz"
    stabilizer = None if use_ptz else OpticalFlowEMAStabilizer(fw=fw, fh=fh, max_ema_alpha=max_ema_alpha)

    # Muestreo ligero en Pasada 1 (~100 frames a 640px) para entrenar TeamColorClassifier sin re-leer el video
    team_sample_max = 100
    est_steps = max(1, (total_frames // stride) if total_frames else 3000)
    team_sample_every = max(1, est_steps // team_sample_max)
    team_sample_w = min(fw, 640) if fw > 640 else fw
    team_sample_sx = team_sample_w / float(max(fw, 1))
    team_sample_h = max(32, int(round(fh * team_sample_sx)))
    team_sample_sy = team_sample_h / float(max(fh, 1))
    team_sampled_frames: dict[int, tuple[np.ndarray, float, float]] = {}

    ball_raw_csv = ball_dir / "detections_raw.csv"
    player_raw_csv = player_dir / "detections_player.csv"
    homo_metrics_csv = homo_dir / "keypoints_metrics.csv"
    homo_corr_csv = homo_dir / "keypoints_pasada2_corregidos.csv"
    proj_csv = combined_dir / "projections_2d.csv"

    h_p2f_by_frame: dict[int, Optional[np.ndarray]] = {}
    ptz_signatures: list[FrameSignature] = []
    ptz_frame_indices: list[int] = []
    ptz_kpt_dets: list[Optional[FrameKeypointDetections]] = []
    ptz_player_boxes: list[list[tuple[float, float, float, float]]] = []
    processed_frames = 0
    yolo_eval_frames = 0
    valid_homographies = 0
    ema_resets = 0
    start_t = time.perf_counter()

    # =========================================================================
    # PASADA 1: Lectura única acelerada + 3 modelos + muestreo ligero de color
    # =========================================================================
    print("[COMBINED Pasada 1/2] Inferencia conjunta (ball + player + homography)...", flush=True)
    with (
        ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=stride) as reader,
        open(ball_raw_csv, mode="w", newline="", encoding="utf-8") as f_ball,
        open(player_raw_csv, mode="w", newline="", encoding="utf-8") as f_player,
        open(homo_metrics_csv, mode="w", newline="", encoding="utf-8") as f_h_metrics,
        open(homo_corr_csv, mode="w", newline="", encoding="utf-8") as f_h_corr,
    ):
        w_ball = csv.writer(f_ball)
        w_ball.writerow(["frame", "class_id", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])

        w_player = csv.writer(f_player)
        w_player.writerow(["frame", "class_id", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])

        w_h_metrics = csv.writer(f_h_metrics)
        w_h_metrics.writerow([
            "frame", "kpt_id", "det_px_x", "det_px_y", "proj_px_x", "proj_px_y",
            "kpt_conf", "real_m_x", "real_m_y", "est_m_x", "est_m_y", "dist_m",
        ])

        w_h_corr = csv.writer(f_h_corr)
        w_h_corr.writerow([
            "frame", "kpt_id", "estado", "motivo", "usado_h", "kpt_conf",
            "det_px_x", "det_px_y", "ema_px_x", "ema_px_y", "diff_px",
            "real_m_x", "real_m_y", "ema_m_x", "ema_m_y", "dist_ema_m",
            "n_inliers_h", "ema_reset",
        ])

        read_batch_size = max(1, ball_batch_size, player_batch_size)
        use_shared_gpu_preproc = (
            use_ptz
            and is_cuda_device(ball_device)
            and is_cuda_device(player_device)
            and is_cuda_device(homo_device)
        )
        ball_hw = normalize_imgsz_hw(ball_imgsz)
        player_hw = normalize_imgsz_hw(player_imgsz)
        homo_hw = normalize_imgsz_hw(homo_imgsz)
        unique_gpu_sizes = list({ball_hw, player_hw, homo_hw})
        if use_shared_gpu_preproc:
            print(
                f"[COMBINED][GPU] Preprocesamiento compartido en CUDA activo -> tamaños únicos={unique_gpu_sizes}",
                flush=True,
            )

        batch_indices: list[int] = []
        batch_frames: list[np.ndarray] = []
        homo_pending_frames: list[np.ndarray] = []
        homo_pending_tensors: list[torch.Tensor] = []
        homo_pending_seq_pos: list[int] = []
        homo_gpu_meta: Optional[LetterboxMeta] = None
        t_pre_acc = 0.0
        t_ball_acc = 0.0
        t_player_acc = 0.0
        t_homo_acc = 0.0
        t_sig_acc = 0.0
        win_start_t = start_t
        win_frames = 0

        def _flush_homo_pending(force: bool = False) -> None:
            nonlocal yolo_eval_frames, t_homo_acc
            pending_count = len(homo_pending_tensors) if use_shared_gpu_preproc else len(homo_pending_frames)
            if pending_count == 0:
                return
            if not force and pending_count < homo_batch_size:
                return
            t0_h = time.perf_counter()
            while (len(homo_pending_tensors) if use_shared_gpu_preproc else len(homo_pending_frames)) > 0 and (
                force or (len(homo_pending_tensors) if use_shared_gpu_preproc else len(homo_pending_frames)) >= homo_batch_size
            ):
                cur_n = len(homo_pending_tensors) if use_shared_gpu_preproc else len(homo_pending_frames)
                take = min(cur_n, homo_batch_size) if homo_batch_size > 1 else cur_n
                sub_pos = homo_pending_seq_pos[:take]
                del homo_pending_seq_pos[:take]
                yolo_eval_frames += take
                if use_shared_gpu_preproc:
                    sub_t = torch.stack(homo_pending_tensors[:take], dim=0)
                    del homo_pending_tensors[:take]
                    homo_results = _predict_tensor_batch_safe(
                        homo_model,
                        sub_t,
                        imgsz=homo_imgsz,
                        conf=homo_conf,
                        max_det=10,
                        device=homo_device,
                        batch_size=homo_batch_size,
                        pad_static_batch=homo_pad_static,
                    )
                else:
                    sub_frames = homo_pending_frames[:take]
                    del homo_pending_frames[:take]
                    homo_results = _predict_batch_safe(
                        homo_model,
                        sub_frames,
                        imgsz=homo_imgsz,
                        conf=homo_conf,
                        max_det=10,
                        device=homo_device,
                        batch_size=homo_batch_size,
                        pad_static_batch=homo_pad_static,
                    )
                for seq_pos, res_h in zip(sub_pos, homo_results):
                    xy_all, conf_all = _extract_first_keypoints(res_h, len(MODEL_VERTICES))
                    if use_shared_gpu_preproc and homo_gpu_meta is not None and len(xy_all) > 0:
                        xy_all = unscale_keypoints_xy(xy_all, homo_gpu_meta)
                    mask = conf_all > kpt_conf_thresh if len(xy_all) > 0 else np.zeros((0,), dtype=bool)
                    if mask.any():
                        det_idx = np.flatnonzero(mask)
                        ptz_kpt_dets[seq_pos] = FrameKeypointDetections(
                            pitch_pts=MODEL_VERTICES[det_idx],
                            frame_pts=xy_all[det_idx],
                            confs=conf_all[det_idx],
                            labels=[MODEL_KEYPOINT_LABELS[i] for i in det_idx],
                        )
                    else:
                        ptz_kpt_dets[seq_pos] = FrameKeypointDetections(
                            pitch_pts=np.empty((0, 2), dtype=np.float32),
                            frame_pts=np.empty((0, 2), dtype=np.float32),
                            confs=np.empty((0,), dtype=np.float32),
                            labels=[],
                        )
            t_homo_acc += time.perf_counter() - t0_h

        def _flush_batch() -> None:
            nonlocal processed_frames, yolo_eval_frames, valid_homographies, ema_resets
            nonlocal t_pre_acc, t_ball_acc, t_player_acc, t_homo_acc, t_sig_acc, win_start_t, win_frames, homo_gpu_meta
            if not batch_frames:
                return

            gpu_tensors: Optional[dict[tuple[int, int], tuple[torch.Tensor, LetterboxMeta]]] = None
            if use_shared_gpu_preproc:
                t0_pre = time.perf_counter()
                gpu_tensors = build_shared_gpu_tensors(batch_frames, unique_gpu_sizes, device=ball_device)
                t_pre_acc += time.perf_counter() - t0_pre

            # 1) Ball (micro-lote + tensor CUDA compartido o fallback CPU)
            t0 = time.perf_counter()
            if gpu_tensors is not None:
                b_tensor, b_meta = gpu_tensors[ball_hw]
                ball_results = _predict_tensor_batch_safe(
                    ball_model,
                    b_tensor,
                    imgsz=ball_imgsz,
                    conf=ball_conf,
                    classes=[ball_class_id],
                    max_det=10,
                    device=ball_device,
                    batch_size=ball_batch_size,
                    pad_static_batch=ball_pad_static,
                )
            else:
                b_meta = None
                ball_results = _predict_batch_safe(
                    ball_model,
                    batch_frames,
                    imgsz=ball_imgsz,
                    conf=ball_conf,
                    classes=[ball_class_id],
                    max_det=10,
                    device=ball_device,
                    batch_size=ball_batch_size,
                    pad_static_batch=ball_pad_static,
                )
            ball_rows: list[list[Any]] = []
            for frame_idx, res_b in zip(batch_indices, ball_results):
                xyxy_b, cls_b, conf_b = _extract_boxes_fast(res_b)
                if b_meta is not None and len(xyxy_b) > 0:
                    xyxy_b = unscale_boxes_xyxy(xyxy_b, b_meta)
                for i in range(len(xyxy_b)):
                    x1, y1, x2, y2 = float(xyxy_b[i, 0]), float(xyxy_b[i, 1]), float(xyxy_b[i, 2]), float(xyxy_b[i, 3])
                    cls_id = int(cls_b[i]) if i < len(cls_b) else ball_class_id
                    conf = float(conf_b[i]) if i < len(conf_b) else 0.0
                    ball_rows.append([
                        frame_idx, cls_id, f"{conf:.4f}",
                        f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                        f"{(x1 + x2) * 0.5:.2f}", f"{(y1 + y2) * 0.5:.2f}",
                        f"{x2 - x1:.2f}", f"{y2 - y1:.2f}",
                    ])
            if ball_rows:
                w_ball.writerows(ball_rows)
            t_ball_acc += time.perf_counter() - t0

            # 2) Player (micro-lote + tensor CUDA compartido o fallback CPU)
            t0 = time.perf_counter()
            if gpu_tensors is not None:
                p_tensor, p_meta = gpu_tensors[player_hw]
                player_results = _predict_tensor_batch_safe(
                    player_model,
                    p_tensor,
                    imgsz=player_imgsz,
                    conf=player_conf,
                    classes=player_classes,
                    max_det=60,
                    device=player_device,
                    batch_size=player_batch_size,
                    pad_static_batch=player_pad_static,
                )
            else:
                p_meta = None
                player_results = _predict_batch_safe(
                    player_model,
                    batch_frames,
                    imgsz=player_imgsz,
                    conf=player_conf,
                    classes=player_classes,
                    max_det=60,
                    device=player_device,
                    batch_size=player_batch_size,
                    pad_static_batch=player_pad_static,
                )
            player_rows: list[list[Any]] = []
            batch_p_boxes: list[list[tuple[float, float, float, float]]] = []
            for frame_idx, res_p in zip(batch_indices, player_results):
                xyxy_p, cls_p, conf_p = _extract_boxes_fast(res_p)
                if p_meta is not None and len(xyxy_p) > 0:
                    xyxy_p = unscale_boxes_xyxy(xyxy_p, p_meta)
                frame_p_boxes: list[tuple[float, float, float, float]] = []
                for i in range(len(xyxy_p)):
                    cls_id = int(cls_p[i]) if i < len(cls_p) else -1
                    if cls_id in player_exclude:
                        continue
                    x1, y1, x2, y2 = float(xyxy_p[i, 0]), float(xyxy_p[i, 1]), float(xyxy_p[i, 2]), float(xyxy_p[i, 3])
                    frame_p_boxes.append((x1, y1, x2, y2))
                    conf = float(conf_p[i]) if i < len(conf_p) else 0.0
                    player_rows.append([
                        frame_idx, cls_id, f"{conf:.4f}",
                        f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                        f"{(x1 + x2) * 0.5:.2f}", f"{(y1 + y2) * 0.5:.2f}",
                        f"{x2 - x1:.2f}", f"{y2 - y1:.2f}",
                    ])
                batch_p_boxes.append(frame_p_boxes)
            if player_rows:
                w_player.writerows(player_rows)
            t_player_acc += time.perf_counter() - t0

            # 3) Homography
            if use_ptz:
                h_tensor_batch: Optional[torch.Tensor] = None
                if gpu_tensors is not None:
                    h_tensor_batch, homo_gpu_meta = gpu_tensors[homo_hw]

                t0_sig = time.perf_counter()
                for local_i, (frame_idx, frame, frame_p_boxes) in enumerate(zip(batch_indices, batch_frames, batch_p_boxes)):
                    ptz_signatures.append(compute_frame_signature(frame, h_cfg.shot_cut))
                    ptz_frame_indices.append(frame_idx)
                    ptz_player_boxes.append(frame_p_boxes)
                    seq_pos = len(ptz_kpt_dets)
                    ptz_kpt_dets.append(None)
                    if (processed_frames + local_i) % homo_yolo_stride == 0:
                        homo_pending_seq_pos.append(seq_pos)
                        if h_tensor_batch is not None:
                            homo_pending_tensors.append(h_tensor_batch[local_i])
                        else:
                            homo_pending_frames.append(frame)
                t_sig_acc += time.perf_counter() - t0_sig

                _flush_homo_pending(force=False)

                for frame_idx in batch_indices:
                    processed_frames += 1
                    win_frames += 1
                    if processed_frames % log_interval == 0 or (total_frames and frame_idx + 1 >= total_frames):
                        now_t = time.perf_counter()
                        win_elapsed = now_t - win_start_t
                        inst_fps = win_frames / win_elapsed if win_elapsed > 0 else 0.0
                        pct = ((frame_idx + 1) / total_frames) * 100 if total_frames else 0.0
                        wf = max(1, win_frames)
                        pre_ms = (t_pre_acc / wf) * 1000.0
                        b_ms = (t_ball_acc / wf) * 1000.0
                        p_ms = (t_player_acc / wf) * 1000.0
                        h_ms = (t_homo_acc / wf) * 1000.0
                        s_ms = (t_sig_acc / wf) * 1000.0
                        print(
                            f"[COMBINED Pasada 1/2][PTZ] Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%) "
                            f"| {inst_fps:.2f} FPS (batch={read_batch_size}, homo_batch={homo_batch_size}, homo_stride={homo_yolo_stride}) "
                            f"| ms/f: pre={pre_ms:.1f} ball={b_ms:.1f} player={p_ms:.1f} homo={h_ms:.1f} sig={s_ms:.1f}",
                            flush=True,
                        )
                        t_pre_acc = 0.0
                        t_ball_acc = 0.0
                        t_player_acc = 0.0
                        t_homo_acc = 0.0
                        t_sig_acc = 0.0
                        win_start_t = now_t
                        win_frames = 0
            else:
                assert stabilizer is not None
                for local_i, (frame_idx, frame) in enumerate(zip(batch_indices, batch_frames)):
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    stabilizer.track_step(gray)

                    if processed_frames % homo_yolo_stride == 0:
                        yolo_eval_frames += 1
                        res_h = homo_model(frame, imgsz=homo_imgsz, conf=homo_conf, device=homo_device, verbose=False)[0]
                        xy_all, conf_all = _extract_first_keypoints(res_h, len(MODEL_VERTICES))
                        mask = conf_all > kpt_conf_thresh if len(xy_all) > 0 else np.zeros((0,), dtype=bool)

                        if mask.any():
                            det_idx = np.flatnonzero(mask)
                            frame_pts = xy_all[det_idx]
                            pitch_pts = MODEL_VERTICES[det_idx]
                            confs = conf_all[det_idx]
                            labels = [MODEL_KEYPOINT_LABELS[i] for i in det_idx]

                            use_gate = (
                                stabilizer.h_ema is not None
                                and stabilizer.frames_since_yolo <= 60
                                and stabilizer.consecutive_yolo_misses < (
                                    10 if stabilizer.last_lk_inliers >= stabilizer.min_lk_inliers else 3
                                )
                            )
                            h_meas, used_mask, n_prim, reasons = solve_homography_two_pass(
                                labels=labels,
                                frame_pts=frame_pts,
                                pitch_pts=pitch_pts,
                                confs=confs,
                                fw=fw,
                                fh=fh,
                                h_gate=stabilizer.h_ema if use_gate else None,
                                lk_inliers=stabilizer.last_lk_inliers,
                                border_margin_px=border_margin_px,
                                gating_radius_px=gating_radius_px,
                                ransac_thresh_px=ransac_thresh_px,
                                pass2_primary_thresh_px=pass2_primary_thresh_px,
                                pass2_secondary_thresh_px=pass2_secondary_thresh_px,
                                secondary_ids=SECONDARY_KPT_IDS,
                                min_lk_inliers=stabilizer.min_lk_inliers,
                            )

                            if h_meas is not None:
                                h_ema, is_reset = stabilizer.update_ema(
                                    h_meas, int(used_mask.sum()), n_prim, used_frame_pts=frame_pts[used_mask]
                                )
                                valid_homographies += 1
                                if is_reset:
                                    ema_resets += 1

                                ema_p2f = ViewTransformer.from_matrix(h_ema)
                                ema_f2p = ema_p2f.inverse()
                                meas_p2f = ViewTransformer.from_matrix(h_meas)
                                meas_f2p = meas_p2f.inverse()

                                proj_raw_px = meas_p2f.transform_points(pitch_pts)
                                est_raw_cm = meas_f2p.transform_points(frame_pts)
                                ema_px = ema_p2f.transform_points(pitch_pts)
                                ema_cm = ema_f2p.transform_points(frame_pts)
                                n_inl_h = int(used_mask.sum())
                                reset_flag = 1 if is_reset else 0

                                for i, kpt_id in enumerate(labels):
                                    rx_m, ry_m = pitch_pts[i, 0] / 100.0, pitch_pts[i, 1] / 100.0
                                    erx_m, ery_m = est_raw_cm[i, 0] / 100.0, est_raw_cm[i, 1] / 100.0
                                    dist_raw_m = float(np.hypot(rx_m - erx_m, ry_m - ery_m))
                                    w_h_metrics.writerow([
                                        frame_idx, kpt_id,
                                        f"{frame_pts[i, 0]:.2f}", f"{frame_pts[i, 1]:.2f}",
                                        f"{proj_raw_px[i, 0]:.2f}", f"{proj_raw_px[i, 1]:.2f}",
                                        f"{confs[i]:.4f}",
                                        f"{rx_m:.3f}", f"{ry_m:.3f}",
                                        f"{erx_m:.3f}", f"{ery_m:.3f}",
                                        f"{dist_raw_m:.3f}",
                                    ])

                                    emx_m, emy_m = ema_cm[i, 0] / 100.0, ema_cm[i, 1] / 100.0
                                    diff_px = float(np.hypot(frame_pts[i, 0] - ema_px[i, 0], frame_pts[i, 1] - ema_px[i, 1]))
                                    dist_ema_m = float(np.hypot(rx_m - emx_m, ry_m - emy_m))
                                    is_used = bool(used_mask[i])
                                    w_h_corr.writerow([
                                        frame_idx, kpt_id,
                                        "aceptado" if is_used else "rechazado",
                                        "ok" if is_used else reasons[i],
                                        1 if is_used else 0,
                                        f"{confs[i]:.4f}",
                                        f"{frame_pts[i, 0]:.2f}", f"{frame_pts[i, 1]:.2f}",
                                        f"{ema_px[i, 0]:.2f}", f"{ema_px[i, 1]:.2f}",
                                        f"{diff_px:.2f}",
                                        f"{rx_m:.3f}", f"{ry_m:.3f}",
                                        f"{emx_m:.3f}", f"{emy_m:.3f}",
                                        f"{dist_ema_m:.3f}",
                                        n_inl_h, reset_flag,
                                    ])
                            else:
                                stabilizer.consecutive_yolo_misses += 1
                                if stabilizer.consecutive_yolo_misses > max_consecutive_misses:
                                    stabilizer.h_ema = None
                        else:
                            stabilizer.consecutive_yolo_misses += 1
                            if stabilizer.consecutive_yolo_misses > max_consecutive_misses:
                                stabilizer.h_ema = None

                    h_p2f_by_frame[frame_idx] = stabilizer.h_ema.copy() if stabilizer.h_ema is not None else None

                    processed_frames += 1
                    if processed_frames % log_interval == 0 or (total_frames and frame_idx + 1 >= total_frames):
                        elapsed = time.perf_counter() - start_t
                        fps = processed_frames / elapsed if elapsed > 0 else 0.0
                        pct = ((frame_idx + 1) / total_frames) * 100 if total_frames else 0.0
                        print(
                            f"[COMBINED Pasada 1/2] Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%) "
                            f"| {fps:.2f} FPS | H válidas: {valid_homographies}/{yolo_eval_frames}",
                            flush=True,
                        )

            batch_indices.clear()
            batch_frames.clear()

        seen_in_pass1 = 0
        for frame_idx, frame in reader:
            if (
                seen_in_pass1 % team_sample_every == 0
                and len(team_sampled_frames) < team_sample_max
            ):
                small_f = (
                    cv2.resize(frame, (team_sample_w, team_sample_h), interpolation=cv2.INTER_AREA)
                    if (team_sample_w != fw or team_sample_h != fh)
                    else frame.copy()
                )
                team_sampled_frames[frame_idx] = (small_f, team_sample_sx, team_sample_sy)
            seen_in_pass1 += 1

            batch_indices.append(frame_idx)
            batch_frames.append(frame)
            if len(batch_frames) >= read_batch_size:
                _flush_batch()
        _flush_batch()
        if use_ptz:
            _flush_homo_pending(force=True)

    cam_pos_est_cm: Optional[np.ndarray] = None
    approx_focal_px: float = float(fw) * 1.15
    ptz_segments_out: list[Any] = []
    ptz_reproj_err_by_frame: dict[int, float] = {}
    if use_ptz and ptz_signatures:
        t_stage = time.perf_counter()
        print("[COMBINED][PTZ] Calibrando cámara fija y suavizando secuencia (modo streaming)...", flush=True)
        ptz_res = solve_ptz_homography_sequence(
            frames_bgr=None,
            detections_by_frame=ptz_kpt_dets,
            cfg=h_cfg,
            player_bboxes_by_frame=ptz_player_boxes,
            signatures=ptz_signatures,
            frame_size=(fw, fh),
            video_path=video_path,
            frame_indices=ptz_frame_indices,
            work_max_width=640,
        )
        print(f"[COMBINED][TIMER] PTZ homografía completado en {time.perf_counter() - t_stage:.1f}s", flush=True)
        cam_pos_est_cm = ptz_res.cam_pos_cm
        ptz_segments_out = list(ptz_res.segments)
        for f_idx_p, p_sm in zip(ptz_frame_indices, ptz_res.smooth_ptz_params):
            if p_sm is not None and p_sm.valid:
                ptz_reproj_err_by_frame[f_idx_p] = float(p_sm.reproj_err_px)
        valid_focals = [p.focal_px for p in ptz_res.smooth_ptz_params if p is not None and p.valid]
        if valid_focals:
            approx_focal_px = float(np.median(valid_focals))
        n_valid_ptz = sum(1 for hm in ptz_res.h_matrices if hm is not None)
        print(
            f"[COMBINED][PTZ] Segmentos={len(ptz_res.segments)} | "
            f"Cámara principal={int(ptz_res.is_main_frame.sum())}/{len(ptz_signatures)} | "
            f"cam_pos_cm={[round(float(v), 1) for v in ptz_res.cam_pos_cm]} | "
            f"calib_rmse_px={ptz_res.calib_rmse_px:.2f} | H válidas={n_valid_ptz}/{len(ptz_signatures)}",
            flush=True,
        )
        for f_idx, h_mat in zip(ptz_frame_indices, ptz_res.h_matrices):
            h_p2f_by_frame[f_idx] = h_mat
        ptz_signatures.clear()
        ptz_player_boxes.clear()

    # Precomputar transformadores frame -> cancha (cm) UNA SOLA VEZ
    f2p_by_frame: dict[int, Optional[ViewTransformer]] = {}
    for fr, h_p2f in h_p2f_by_frame.items():
        if h_p2f is not None:
            try:
                f2p_by_frame[fr] = ViewTransformer.from_matrix(h_p2f).inverse()
            except np.linalg.LinAlgError:
                f2p_by_frame[fr] = None
        else:
            f2p_by_frame[fr] = None

    if use_ptz and ptz_frame_indices:
        valid_homographies += export_ptz_homography_csvs(
            homo_metrics_csv=homo_metrics_csv,
            homo_corr_csv=homo_corr_csv,
            frame_indices=ptz_frame_indices,
            kpt_dets=ptz_kpt_dets,
            h_p2f_by_frame=h_p2f_by_frame,
            f2p_by_frame=f2p_by_frame,
        )

    # =========================================================================
    # PASADA 2: Postprocesamiento de balón y jugadores
    # =========================================================================
    print("[COMBINED Pasada 2/2] Postprocesando balón y jugadores...", flush=True)

    t_stage = time.perf_counter()
    run_ball_pp = bool(ball_cfg.get("run_postprocess", True))
    if run_ball_pp:
        cfg_ball_pp = copy.deepcopy(cfg)
        cfg_ball_pp["task_output_dir"] = str(ball_dir)
        cfg_ball_pp.setdefault("ball", {}).setdefault("postprocess", {})["render_video"] = False
        ball_pp_metrics = run_ball_postprocess(cfg_ball_pp, ball_raw_csv)
        ball_by_f = load_ball_csv(Path(ball_pp_metrics["csv_clean"]), is_clean=True)
    else:
        ball_pp_metrics = {"skipped": True, "csv_raw": str(ball_raw_csv)}
        ball_by_f = load_ball_csv(ball_raw_csv, is_clean=False)
    print(f"[COMBINED][TIMER] Ball postprocess completado en {time.perf_counter() - t_stage:.1f}s", flush=True)

    t_stage = time.perf_counter()
    run_player_pp = bool(player_cfg.get("run_postprocess", True))
    if run_player_pp:
        cfg_player_pp = copy.deepcopy(cfg)
        cfg_player_pp["task_output_dir"] = str(player_dir)
        cfg_player_pp.setdefault("player", {}).setdefault("postprocess", {})["render_video"] = False
        player_pp_metrics = run_player_postprocess(cfg_player_pp, player_raw_csv)
        players_by_f = load_players_csv(Path(player_pp_metrics["csv_clean"]), is_clean=True)
    else:
        player_pp_metrics = {"skipped": True, "csv_raw": str(player_raw_csv)}
        players_by_f = load_players_csv(player_raw_csv, is_clean=False)
    print(f"[COMBINED][TIMER] Player postprocess completado en {time.perf_counter() - t_stage:.1f}s", flush=True)

    eff_fps = float(max(1.0, (video_info.fps / stride) if video_info.fps else 30.0))
    ball_2d_by_f, detected_arcs = flatten_ball_for_2d(
        ball_by_f,
        f2p_by_frame,
        fps=eff_fps,
        cam_pos_cm=cam_pos_est_cm,
        approx_focal_px=approx_focal_px,
    )
    print(f"[COMBINED] Parábolas aéreas proyectadas al suelo 2D ({len(detected_arcs)}): {detected_arcs}", flush=True)

    t_stage = time.perf_counter()
    print("[COMBINED] Suavizando trayectorias 2D de jugadores (Savitzky-Golay)...", flush=True)
    smooth_players_2d = smooth_player_2d_tracks(players_by_f, f2p_by_frame, fps=eff_fps, min_track_frames=12)
    print(f"[COMBINED][TIMER] Smooth2D completado en {time.perf_counter() - t_stage:.1f}s", flush=True)

    if not ptz_segments_out and h_p2f_by_frame:
        min_fr, max_fr = min(h_p2f_by_frame.keys()), max(h_p2f_by_frame.keys())
        ptz_segments_out = [ShotSegment(0, min_fr, max_fr + 1, True, 0.5, 1.0, "default")]
    cam_pos_for_ctx = cam_pos_est_cm if cam_pos_est_cm is not None else np.array(h_cfg.ptz.default_cam_pos_cm, dtype=np.float64)
    homo_npz_path, shot_segs_path = save_camera_context(
        out_dir=homo_dir,
        h_p2f_by_frame=h_p2f_by_frame,
        segments=ptz_segments_out,
        cam_pos_cm=cam_pos_for_ctx,
        fps=eff_fps,
        frame_size=(fw, fh),
        reproj_err_by_frame=ptz_reproj_err_by_frame,
    )
    cam_ctx = CameraContext(
        h_p2f_by_frame=h_p2f_by_frame,
        reproj_err_by_frame=ptz_reproj_err_by_frame,
        segments=ptz_segments_out,
        cam_pos_cm=cam_pos_for_ctx,
        fps=eff_fps,
        frame_size=(fw, fh),
    )

    t_stage = time.perf_counter()
    print("[COMBINED] Clasificando equipos por color de camiseta (CIELAB + K-Means)...", flush=True)
    if team_sampled_frames:
        team_clf = fit_team_classifier_from_samples(team_sampled_frames, players_by_f)
        team_sampled_frames.clear()
    else:
        team_clf = fit_team_classifier_from_video(video_path, players_by_f, max_sample_frames=100)
    print(f"[COMBINED][TIMER] TeamClassifier completado en {time.perf_counter() - t_stage:.1f}s", flush=True)
    team_a_bgr, team_b_bgr = team_clf.get_team_colors()
    team_colors_log_path = player_dir / "team_colors_log.json"
    team_log = team_clf.export_color_log(team_colors_log_path)
    print(
        f"[COMBINED] Colores detectados (modo={team_log['clustering_mode']}, chroma_spread={team_log['chroma_spread']}): "
        f"Equipo A={team_a_bgr} ({team_log['teams']['TEAM_A']['display_hex']}, n={team_log['teams']['TEAM_A']['track_count']}) | "
        f"Equipo B={team_b_bgr} ({team_log['teams']['TEAM_B']['display_hex']}, n={team_log['teams']['TEAM_B']['track_count']}) | "
        f"Log={team_colors_log_path}",
        flush=True,
    )

    profile_name = cfg.get("name", "run")
    videos_dir = Path(cfg.get("videos_output_dir", combined_dir))
    videos_dir.mkdir(parents=True, exist_ok=True)

    # Detección de eventos ANTES del render para etiquetarlos en el único video final
    ev_cfg = EventDetectionConfig.from_dict(cfg)
    events_metrics: Optional[dict[str, Any]] = None
    ev_list_rt: list[Any] = []
    ev_touch_by_frame: dict[int, Any] = {}
    ev_state_by_frame: dict[int, str] = {}
    ev_attack_dir: dict[int, int] = {0: 1, 1: -1}
    if ev_cfg.enabled:
        t_stage = time.perf_counter()
        print("[COMBINED] Ejecutando detección de eventos (pases y remates)...", flush=True)
        for fr_b, b_entry in ball_2d_by_f.items():
            if b_entry.get("pitch_m") is None:
                pm_b = project_px_to_m(f2p_by_frame.get(fr_b), float(b_entry["cx"]), float(b_entry["cy"]))
                if pm_b is not None:
                    b_entry["pitch_m"] = (float(pm_b[0]), float(pm_b[1]))
        team_by_track_map = team_clf.get_track_assignments()
        events_dir = base_out / "events"
        events_metrics = run_event_detection_from_memory(
            ball_raw_by_frame=ball_by_f,
            ball_2d_by_frame=ball_2d_by_f,
            players_by_frame_raw=players_by_f,
            smooth_players_2d=smooth_players_2d,
            team_by_track=team_by_track_map,
            cam_ctx=cam_ctx,
            events_out_dir=events_dir,
            cfg=ev_cfg,
            video_path=video_path,
            videos_out_dir=videos_dir,
            profile_name=profile_name,
            max_frames=max_frames,
            write_debug_video=False,
            return_runtime_objects=True,
        )
        rt_objs = events_metrics.pop("_runtime", {})
        ev_list_rt = rt_objs.get("events", [])
        ev_touch_by_frame = {t.frame: t for t in rt_objs.get("touches", [])}
        ev_state_by_frame = rt_objs.get("state_by_frame", {})
        ev_attack_dir = rt_objs.get("attack_dir", {0: 1, 1: -1})
        print(
            f"[COMBINED][EVENTS] Toques={events_metrics['total_touches']} | "
            f"Eventos={events_metrics['total_events']} {events_metrics['event_counts']} | "
            f"Ataque={events_metrics['attack_direction']} | {time.perf_counter() - t_stage:.1f}s",
            flush=True,
        )

    # =========================================================================
    # PROYECCIÓN 2D + RENDER FINAL (opcional; en modo headless omite decodificación/video)
    # =========================================================================
    render_combined_video = bool(cfg.get("combined", {}).get("render_video", True))
    exp_mode = h_cfg.debug.expanded_view_mode
    exp_video_output: Optional[Path] = (
        videos_dir / f"expanded_{exp_mode}_{profile_name}.mp4"
        if h_cfg.debug.export_expanded_video
        else None
    )

    projected_players = 0
    projected_balls = 0
    frames_with_h = 0
    video_output: Optional[Path] = (videos_dir / f"combined_2d_{profile_name}.mp4") if render_combined_video else None

    if not render_combined_video and exp_video_output is None:
        print("[COMBINED] Modo sin video (render_video=false): exportando projections_2d.csv desde memoria...", flush=True)
        team_map_headless = team_clf.get_track_assignments()
        all_frame_ids = sorted(set(h_p2f_by_frame.keys()) | set(players_by_f.keys()) | set(ball_2d_by_f.keys()))
        with open(proj_csv, mode="w", newline="", encoding="utf-8") as f_proj:
            w_proj = csv.writer(f_proj)
            w_proj.writerow([
                "frame", "entity_type", "track_id", "class_id", "source",
                "confidence", "det_x_px", "det_y_px", "pitch_x_m", "pitch_y_m", "homography_valid", "team_id",
            ])
            for frame_idx in all_frame_ids:
                p_list = players_by_f.get(frame_idx, [])
                vt_f2p = f2p_by_frame.get(frame_idx)
                h_valid = vt_f2p is not None
                if h_valid:
                    frames_with_h += 1

                if vt_f2p is not None and p_list:
                    for p in p_list:
                        tid = int(p["track_id"])
                        if tid >= 0:
                            sm_pt = smooth_players_2d.get((frame_idx, tid))
                            if sm_pt is None:
                                continue
                            xm, ym = sm_pt
                        else:
                            raw_m = project_px_to_m(vt_f2p, float(p["cx"]), float(p["foot_y"]))
                            if raw_m is None:
                                continue
                            xm, ym = float(raw_m[0]), float(raw_m[1])
                        if not (np.isfinite(xm) and np.isfinite(ym)):
                            continue
                        projected_players += 1
                        cid = int(p["class_id"])
                        t_id = 2 if cid == 1 else (3 if cid == 3 else int(team_map_headless.get(tid, 0)))
                        w_proj.writerow([
                            frame_idx, "player", tid, cid, p["source"],
                            f"{p['confidence']:.4f}", f"{p['cx']:.2f}", f"{p['foot_y']:.2f}",
                            f"{xm:.2f}", f"{ym:.2f}", True, t_id,
                        ])

                b_2d = ball_2d_by_f.get(frame_idx)
                if b_2d is not None:
                    b_m: Optional[np.ndarray] = (
                        np.array(b_2d["pitch_m"], dtype=np.float32)
                        if b_2d.get("pitch_m") is not None
                        else project_px_to_m(vt_f2p, b_2d["cx"], b_2d["cy"])
                    )
                    if b_m is not None:
                        projected_balls += 1
                        w_proj.writerow([
                            frame_idx, "ball", 0, 0, b_2d["source"],
                            f"{b_2d['confidence']:.4f}", f"{b_2d['cx']:.2f}", f"{b_2d['cy']:.2f}",
                            f"{b_m[0]:.2f}", f"{b_m[1]:.2f}", h_valid, -1,
                        ])
    else:
        vid_w, vid_h = 960, 540
        canvas_w, canvas_h = 840, 540
        margin_x, margin_top, margin_bot = 35, 55, 25
        pitch_w = canvas_w - 2 * margin_x
        pitch_h = canvas_h - margin_top - margin_bot
        length_m = CONFIG.length / 100.0
        width_m = CONFIG.width / 100.0
        base_pitch = draw_pitch_2d(canvas_w, canvas_h, margin_x, margin_top, margin_bot, CONFIG)
        wireframe_lines = pitch_polylines(CONFIG)
        model_vertices_px_2d = [
            (
                int(round(margin_x + float(np.clip((vx_cm / 100.0) / length_m, 0.0, 1.0)) * pitch_w)),
                int(round(margin_top + float(np.clip((vy_cm / 100.0) / width_m, 0.0, 1.0)) * pitch_h)),
            )
            for vx_cm, vy_cm in MODEL_VERTICES
        ]

        out_fps = float(max(1, round(video_info.fps / stride)) if video_info.fps else 30)
        exp_renderer: Optional[ExpandedPerspectiveRenderer] = (
            ExpandedPerspectiveRenderer(
                cam_pos_cm=cam_pos_est_cm if cam_pos_est_cm is not None else np.array(h_cfg.ptz.default_cam_pos_cm),
                out_size=(1600, 760),
                mode=exp_mode,
                pitch_cfg=CONFIG,
            )
            if exp_video_output is not None
            else None
        )

        box_annotator = sv.BoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(text_scale=0.45, text_thickness=1, text_padding=3)
        ball_trail: deque[tuple[int, int]] = deque(maxlen=15)

        print(f"[COMBINED] Proyectando en plano 2D y renderizando en {video_output}...", flush=True)
        sink = (
            ThreadedVideoWriter(str(video_output), fps=out_fps, size=(vid_w + canvas_w, canvas_h))
            if video_output is not None
            else None
        )
        exp_sink = (
            ThreadedVideoWriter(str(exp_video_output), fps=out_fps, size=(1600, 760))
            if exp_video_output is not None
            else None
        )
        try:
            with (
                ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=stride) as reader,
                open(proj_csv, mode="w", newline="", encoding="utf-8") as f_proj,
            ):
                w_proj = csv.writer(f_proj)
                w_proj.writerow([
                    "frame", "entity_type", "track_id", "class_id", "source",
                    "confidence", "det_x_px", "det_y_px", "pitch_x_m", "pitch_y_m", "homography_valid", "team_id",
                ])

                active_arc_id: int = -1
                aerial_trail_px: list[tuple[tuple[float, float], tuple[float, float]]] = []
                for frame_idx, frame in reader:
                    p_list = players_by_f.get(frame_idx, [])
                    b = ball_by_f.get(frame_idx)
                    h_p2f = h_p2f_by_frame.get(frame_idx)
                    vt_f2p = f2p_by_frame.get(frame_idx)
                    h_valid = vt_f2p is not None
                    if h_valid:
                        frames_with_h += 1

                    panel = base_pitch.copy()

                    # Sombreado suave del campo de visión (FOV) de la cámara sobre la cancha 2D
                    if vt_f2p is not None:
                        fov_corners_px = np.array(
                            [[0.0, 0.08 * fh], [float(fw), 0.08 * fh], [float(fw), float(fh)], [0.0, float(fh)]],
                            dtype=np.float32,
                        )
                        fov_m = vt_f2p.transform_points(fov_corners_px) / 100.0
                        if np.all(np.isfinite(fov_m)):
                            poly_pts = [
                                [
                                    int(round(margin_x + float(np.clip(xm_c / length_m, 0.0, 1.0)) * pitch_w)),
                                    int(round(margin_top + float(np.clip(ym_c / width_m, 0.0, 1.0)) * pitch_h)),
                                ]
                                for xm_c, ym_c in fov_m
                            ]
                            overlay = panel.copy()
                            cv2.fillPoly(overlay, [np.array(poly_pts, dtype=np.int32)], (236, 239, 233))
                            cv2.addWeighted(overlay, 0.55, panel, 0.45, 0.0, panel)
                            draw_pitch_lines_2d(panel, margin_x, margin_top, pitch_w, pitch_h, CONFIG, line_col=(165, 165, 165), thickness=1)

                    # Keypoints de referencia REAL (azul) + keypoints visibles en cámara (magenta, sin round-trip H^-1(H(x)))
                    for rx_p, ry_p in model_vertices_px_2d:
                        cv2.circle(panel, (rx_p, ry_p), 4, (210, 155, 0), -1, cv2.LINE_AA)
                        cv2.circle(panel, (rx_p, ry_p), 4, (60, 60, 60), 1, cv2.LINE_AA)

                    if h_p2f is not None:
                        proj_all_px, valid_all = project_h(MODEL_VERTICES.astype(np.float64), h_p2f)
                        in_frame = (
                            valid_all
                            & (proj_all_px[:, 0] >= 0.0)
                            & (proj_all_px[:, 0] < float(fw))
                            & (proj_all_px[:, 1] >= 0.0)
                            & (proj_all_px[:, 1] < float(fh))
                        )
                        if np.any(in_frame):
                            for k_idx in np.flatnonzero(in_frame):
                                sx_p, sy_p = model_vertices_px_2d[k_idx]
                                cv2.circle(panel, (sx_p, sy_p), 4, (110, 25, 220), -1, cv2.LINE_AA)
                                cv2.circle(panel, (sx_p, sy_p), 4, (40, 40, 40), 1, cv2.LINE_AA)
                                cv2.putText(
                                    panel,
                                    MODEL_KEYPOINT_LABELS[k_idx],
                                    (sx_p + 5, sy_p - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.32,
                                    (95, 25, 165),
                                    1,
                                    cv2.LINE_AA,
                                )

                    # Proyectar jugadores al plano 2D (reutilizando smooth_players_2d sin re-proyectar tracks válidos)
                    if vt_f2p is not None and p_list:
                        for p in p_list:
                            tid = int(p["track_id"])
                            if tid >= 0:
                                sm_pt = smooth_players_2d.get((frame_idx, tid))
                                if sm_pt is None:
                                    continue
                                xm, ym = sm_pt
                            else:
                                raw_m = project_px_to_m(vt_f2p, float(p["cx"]), float(p["foot_y"]))
                                if raw_m is None:
                                    continue
                                xm, ym = float(raw_m[0]), float(raw_m[1])

                            if not (np.isfinite(xm) and np.isfinite(ym)):
                                continue
                            projected_players += 1
                            assign = team_clf.classify_player(
                                track_id=tid,
                                class_id=int(p["class_id"]),
                                frame_bgr=frame,
                                x1=float(p["x1"]),
                                y1=float(p["y1"]),
                                x2=float(p["x2"]),
                                y2=float(p["y2"]),
                            )
                            w_proj.writerow([
                                frame_idx, "player", p["track_id"], p["class_id"], p["source"],
                                f"{p['confidence']:.4f}", f"{p['cx']:.2f}", f"{p['foot_y']:.2f}",
                                f"{xm:.2f}", f"{ym:.2f}", True, assign.team_id,
                            ])
                            nx = float(np.clip(xm / length_m, 0.0, 1.0))
                            ny = float(np.clip(ym / width_m, 0.0, 1.0))
                            px = int(round(margin_x + nx * pitch_w))
                            py = int(round(margin_top + ny * pitch_h))
                            col = assign.color_bgr
                            cv2.circle(panel, (px, py), 9, col, -1, cv2.LINE_AA)
                            cv2.circle(panel, (px, py), 9, (50, 50, 50), 1, cv2.LINE_AA)
                            if tid >= 0:
                                tid_str = str(tid)
                                (tw, th), _ = cv2.getTextSize(tid_str, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                                lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
                                txt_col = (25, 25, 25) if lum > 155 else (255, 255, 255)
                                cv2.putText(
                                    panel,
                                    tid_str,
                                    (px - tw // 2, py + th // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.34,
                                    txt_col,
                                    1,
                                    cv2.LINE_AA,
                                )

                    # Proyectar balón al plano 2D
                    b_2d = ball_2d_by_f.get(frame_idx)
                    ball_status = "MISSING"
                    ball_drawn = False
                    if b_2d is not None:
                        ball_status = b_2d["source"]
                        b_m: Optional[np.ndarray] = (
                            np.array(b_2d["pitch_m"], dtype=np.float32)
                            if b_2d.get("pitch_m") is not None
                            else project_px_to_m(vt_f2p, b_2d["cx"], b_2d["cy"])
                        )
                        if b_m is not None:
                            projected_balls += 1
                            w_proj.writerow([
                                frame_idx, "ball", 0, 0, b_2d["source"],
                                f"{b_2d['confidence']:.4f}", f"{b_2d['cx']:.2f}", f"{b_2d['cy']:.2f}",
                                f"{b_m[0]:.2f}", f"{b_m[1]:.2f}", h_valid, -1,
                            ])
                            bx = int(round(margin_x + float(np.clip(b_m[0] / length_m, 0.0, 1.0)) * pitch_w))
                            by = int(round(margin_top + float(np.clip(b_m[1] / width_m, 0.0, 1.0)) * pitch_h))
                            ball_trail.append((bx, by))
                            ball_drawn = True

                    for i in range(1, len(ball_trail)):
                        alpha = i / len(ball_trail)
                        cv2.line(panel, ball_trail[i - 1], ball_trail[i], (0, int(195 + 40 * alpha), 255), 2, cv2.LINE_AA)
                    if ball_trail and ball_drawn:
                        z_norm = float(b_2d.get("z_norm", 0.0)) if b_2d is not None else 0.0
                        radius = int(round(6 + 3 * z_norm))
                        cv2.circle(panel, ball_trail[-1], radius, (0, 235, 255), -1, cv2.LINE_AA)
                        cv2.circle(panel, ball_trail[-1], radius, (30, 30, 30), 1, cv2.LINE_AA)

                    h_txt = "H: OK" if h_valid else "H: N/A"
                    cv2.putText(
                        panel,
                        f"Jugadores: {len(p_list)} | Balon: {ball_status} | {h_txt}",
                        (14, 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (40, 45, 52),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.circle(panel, (canvas_w - 355, 22), 5, team_a_bgr, -1, cv2.LINE_AA)
                    cv2.circle(panel, (canvas_w - 355, 22), 5, (50, 50, 50), 1, cv2.LINE_AA)
                    cv2.putText(panel, "Eq A", (canvas_w - 346, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                    cv2.circle(panel, (canvas_w - 305, 22), 5, team_b_bgr, -1, cv2.LINE_AA)
                    cv2.circle(panel, (canvas_w - 305, 22), 5, (50, 50, 50), 1, cv2.LINE_AA)
                    cv2.putText(panel, "Eq B", (canvas_w - 296, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                    cv2.circle(panel, (canvas_w - 245, 22), 4, (210, 155, 0), -1, cv2.LINE_AA)
                    cv2.putText(panel, "KPT Real", (canvas_w - 236, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                    cv2.circle(panel, (canvas_w - 160, 22), 4, (110, 25, 220), -1, cv2.LINE_AA)
                    cv2.putText(panel, "KPT Suav", (canvas_w - 151, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (55, 60, 68), 1, cv2.LINE_AA)
                    cv2.putText(panel, "105x68m", (canvas_w - 72, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 125, 132), 1, cv2.LINE_AA)

                    cur_arc_id = int(b_2d.get("arc_id", -1)) if b_2d is not None else -1
                    if cur_arc_id >= 0 and h_p2f is not None and b_2d is not None and b_2d.get("pitch_m") is not None:
                        if cur_arc_id != active_arc_id:
                            active_arc_id = cur_arc_id
                            aerial_trail_px.clear()
                        sm = b_2d["pitch_m"]
                        shad_xy, shad_ok = project_h(np.array([[sm[0] * 100.0, sm[1] * 100.0]], dtype=np.float64), h_p2f)
                        if bool(shad_ok[0]):
                            ball_px = (float(b["cx"]), float(b["cy"])) if b is not None else (float(b_2d["cx"]), float(b_2d["cy"]))
                            aerial_trail_px.append((ball_px, (float(shad_xy[0, 0]), float(shad_xy[0, 1]))))
                    elif active_arc_id != -1:
                        active_arc_id = -1
                        aerial_trail_px.clear()

                    active_evs = [ev for ev in ev_list_rt if ev.start_frame <= frame_idx <= ev.end_frame + 18]
                    recent_ts = [ev_touch_by_frame[frame_idx + df] for df in range(-3, 4) if (frame_idx + df) in ev_touch_by_frame]
                    for ev in active_evs:
                        if ev.origin_m is None or ev.target_m is None:
                            continue
                        col_ev = (
                            (0, 190, 0)
                            if ev.event_type == "PASS_COMPLETED"
                            else ((0, 140, 255) if ev.event_type == "SHOT" else (40, 40, 230))
                        )
                        p0_2d = (
                            int(round(margin_x + float(np.clip(ev.origin_m[0] / length_m, 0.0, 1.0)) * pitch_w)),
                            int(round(margin_top + float(np.clip(ev.origin_m[1] / width_m, 0.0, 1.0)) * pitch_h)),
                        )
                        p1_2d = (
                            int(round(margin_x + float(np.clip(ev.target_m[0] / length_m, 0.0, 1.0)) * pitch_w)),
                            int(round(margin_top + float(np.clip(ev.target_m[1] / width_m, 0.0, 1.0)) * pitch_h)),
                        )
                        if ev.event_type == "SHOT":
                            gx = length_m if ev_attack_dir.get(ev.team_id, 1) > 0 else 0.0
                            gt_2d = (
                                int(round(margin_x + float(np.clip(gx / length_m, 0.0, 1.0)) * pitch_w)),
                                int(round(margin_top + float(np.clip((ev_cfg.goal_y_min_m - ev_cfg.goal_margin_m) / width_m, 0.0, 1.0)) * pitch_h)),
                            )
                            gb_2d = (
                                int(round(margin_x + float(np.clip(gx / length_m, 0.0, 1.0)) * pitch_w)),
                                int(round(margin_top + float(np.clip((ev_cfg.goal_y_max_m + ev_cfg.goal_margin_m) / width_m, 0.0, 1.0)) * pitch_h)),
                            )
                            ov_s = panel.copy()
                            cv2.fillPoly(ov_s, [np.array([p0_2d, gt_2d, gb_2d], dtype=np.int32)], (0, 180, 255))
                            cv2.addWeighted(ov_s, 0.25, panel, 0.75, 0.0, panel)
                        cv2.arrowedLine(panel, p0_2d, p1_2d, col_ev, 2, cv2.LINE_AA, tipLength=0.12)
                        cv2.putText(
                            panel,
                            f"{ev.event_type}",
                            (min(canvas_w - 140, max(margin_x, (p0_2d[0] + p1_2d[0]) // 2)), max(margin_top + 14, (p0_2d[1] + p1_2d[1]) // 2 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            col_ev,
                            1,
                            cv2.LINE_AA,
                        )

                    left = annotate_left_panel_sv(
                        frame=frame,
                        frame_idx=frame_idx,
                        players=p_list,
                        ball=b,
                        box_annotator=box_annotator,
                        label_annotator=label_annotator,
                        h_p2f=h_p2f,
                        wireframe_lines=wireframe_lines,
                        vid_w=vid_w,
                        vid_h=vid_h,
                        aerial_trail_px=aerial_trail_px if aerial_trail_px else None,
                        active_events=active_evs if active_evs else None,
                        recent_touches=recent_ts if recent_ts else None,
                        fsm_state=ev_state_by_frame.get(frame_idx),
                    )
                    if sink is not None:
                        sink.write_frame(np.hstack([left, panel]))
                    if exp_sink is not None and exp_renderer is not None:
                        exp_sink.write_frame(exp_renderer.render(frame, h_p2f, frame_idx=frame_idx))
        finally:
            if sink is not None:
                sink.close()
            if exp_sink is not None:
                exp_sink.close()

    t_json = time.perf_counter()
    elapsed_total = t_json - start_t
    tracking_json_path, metadata_json_path = export_tracking_and_metadata_json(
        out_dir=combined_dir,
        video_path=video_path,
        fps=eff_fps,
        frame_size=(fw, fh),
        processed_frames=processed_frames,
        frame_stride=stride,
        players_by_f=players_by_f,
        smooth_players_2d=smooth_players_2d,
        ball_2d_by_f=ball_2d_by_f,
        h_p2f_by_frame=h_p2f_by_frame,
        f2p_by_frame=f2p_by_frame,
        team_by_track=team_clf.get_track_assignments(),
        team_log=team_log,
        events_list=ev_list_rt,
        events_metrics=events_metrics,
        inference_summary={
            "profile": profile_name,
            "model_format": cfg.get("model_format"),
            "device": str(req_device),
            "homography_method": h_cfg.method,
            "yolo_eval_frames_homography": yolo_eval_frames,
            "valid_homographies": valid_homographies,
            "projected_players": projected_players,
            "projected_balls": projected_balls,
            "elapsed_s": round(elapsed_total, 2),
            "fps": round(processed_frames / elapsed_total, 2) if elapsed_total > 0 else 0.0,
        },
        pitch_cfg=CONFIG,
    )
    print(
        f"[COMBINED] Exportados JSON 2D: {tracking_json_path} y {metadata_json_path} "
        f"({time.perf_counter() - t_json:.1f}s)",
        flush=True,
    )

    return {
        "tracking_output_json": str(tracking_json_path),
        "match_metadata_json": str(metadata_json_path),
        "video_2d_combined": str(video_output) if video_output is not None else None,
        "video_expanded_perspective": str(exp_video_output) if exp_video_output is not None else None,
        "homography_sequence_npz": str(homo_npz_path),
        "shot_segments_json": str(shot_segs_path),
        "events": events_metrics,
        "csv_projections_2d": str(proj_csv),
        "csv_ball_raw": str(ball_raw_csv),
        "csv_ball_clean": ball_pp_metrics.get("csv_clean"),
        "csv_player_raw": str(player_raw_csv),
        "csv_player_clean": player_pp_metrics.get("csv_clean"),
        "team_colors_log": str(team_colors_log_path),
        "team_colors": {
            "clustering_mode": team_log.get("clustering_mode"),
            "chroma_spread": team_log.get("chroma_spread"),
            "TEAM_A": {
                "display_hex": team_log["teams"]["TEAM_A"]["display_hex"],
                "display_bgr": team_log["teams"]["TEAM_A"]["display_bgr"],
                "raw_hex": team_log["teams"]["TEAM_A"]["raw_hex"],
                "track_count": team_log["teams"]["TEAM_A"]["track_count"],
            },
            "TEAM_B": {
                "display_hex": team_log["teams"]["TEAM_B"]["display_hex"],
                "display_bgr": team_log["teams"]["TEAM_B"]["display_bgr"],
                "raw_hex": team_log["teams"]["TEAM_B"]["raw_hex"],
                "track_count": team_log["teams"]["TEAM_B"]["track_count"],
            },
        },
        "csv_homography_metrics": str(homo_metrics_csv),
        "csv_homography_corrected": str(homo_corr_csv),
        "processed_frames": processed_frames,
        "yolo_eval_frames_homography": yolo_eval_frames,
        "valid_homographies": valid_homographies,
        "ema_resets": ema_resets,
        "frames_with_valid_homography": frames_with_h,
        "projected_players": projected_players,
        "projected_balls": projected_balls,
        "ball_postprocess": ball_pp_metrics,
        "player_postprocess": player_pp_metrics,
        "elapsed_s": round(elapsed_total, 2),
        "fps": round(processed_frames / elapsed_total, 2) if elapsed_total > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline combinado 2D (ball + player + homography)")
    parser.add_argument("--config", required=True, help="Ruta al YAML (pt.yaml, engine.yaml, openvino.yaml)")
    parser.add_argument("--video", default=None, help="Override ruta del video")
    parser.add_argument("--ball-model", default=None, help="Override modelo de balón")
    parser.add_argument("--player-model", default=None, help="Override modelo de jugadores")
    parser.add_argument("--homography-model", default=None, help="Override modelo de homografía")
    parser.add_argument("--output-dir", default=None, help="Override directorio de salida")
    parser.add_argument("--max-frames", type=int, default=None, help="Límite de frames (-1 para todo)")
    parser.add_argument("--frame-stride", "--stride", dest="frame_stride", type=int, default=None, help="Cada N frames")
    parser.add_argument("--device", default=None, help="Dispositivo (0, cpu, etc.)")
    parser.add_argument("--no-video", action="store_true", help="Omite la generación de videos y exporta solo resultados de inferencia")
    parser.add_argument("--batch-size", type=int, default=None, help="Tamaño de micro-lote para inferencia YOLO/TensorRT (ej. 8 o 16)")
    parser.add_argument("--homo-stride", "--homography-stride", dest="homo_stride", type=int, default=None, help="Ejecuta homografía YOLO cada N frames (balón y jugadores en cada frame)")
    args = parser.parse_args()

    cfg = load_config(
        config_path=args.config,
        task="all",
        video_override=args.video,
        output_dir_override=args.output_dir,
        max_frames_override=args.max_frames,
        device_override=args.device,
        frame_stride_override=args.frame_stride,
        ball_model_override=args.ball_model,
        player_model_override=args.player_model,
        homography_model_override=args.homography_model,
        no_video=args.no_video,
        batch_size_override=args.batch_size,
        homo_stride_override=args.homo_stride,
    )
    metrics = run_combined_2d_pipeline(cfg)
    metrics_path = Path(cfg["task_output_dir"]) / "metrics.json"
    with open(metrics_path, mode="w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
