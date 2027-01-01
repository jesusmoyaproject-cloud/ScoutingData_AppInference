"""Orquestador offline del pipeline de homografía PTZ estabilizado."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from homography.config import HomographyConfig
from homography.line_refinement import build_pitch_line_samples, compute_line_distance_map
from homography.pitch_config import CONFIG
from homography.ptz_model import (
    PTZFrameParams,
    calibrate_global_stadium_ptz,
    optimize_frame_ptz,
)
from homography.shot_cut import (
    FrameSignature,
    ShotSegment,
    compute_frame_signature,
    detect_shot_cuts_from_signatures,
)
from homography.temporal_ptz import MaskedLKTracker, smooth_ptz_segments


@dataclass(frozen=True)
class FrameKeypointDetections:
    """Detecciones de keypoints YOLO de un frame (filtradas por confianza)."""

    pitch_pts: np.ndarray  # (K, 2) cm
    frame_pts: np.ndarray  # (K, 2) px
    confs: np.ndarray      # (K,)
    labels: List[str]


@dataclass
class PTZPipelineResult:
    """Resultado completo de la secuencia PTZ estabilizada."""

    h_matrices: List[Optional[np.ndarray]]
    raw_ptz_params: List[Optional[PTZFrameParams]]
    smooth_ptz_params: List[Optional[PTZFrameParams]]
    segments: List[ShotSegment]
    is_main_frame: np.ndarray
    cam_pos_cm: np.ndarray
    calib_rmse_px: float
    calib_success: bool


def _filter_border_detections(
    det: Optional[FrameKeypointDetections],
    fw: int,
    fh: int,
    margin_px: float,
) -> Optional[FrameKeypointDetections]:
    if det is None or len(det.frame_pts) == 0:
        return det
    x = det.frame_pts[:, 0]
    y = det.frame_pts[:, 1]
    keep = (x >= margin_px) & (x <= fw - margin_px) & (y >= margin_px) & (y <= fh - margin_px)
    if np.all(keep):
        return det
    idx = np.flatnonzero(keep)
    return FrameKeypointDetections(
        pitch_pts=det.pitch_pts[idx],
        frame_pts=det.frame_pts[idx],
        confs=det.confs[idx],
        labels=[det.labels[i] for i in idx],
    )


def solve_ptz_homography_sequence(
    frames_bgr: Optional[Sequence[np.ndarray]],
    detections_by_frame: Sequence[Optional[FrameKeypointDetections]],
    cfg: HomographyConfig,
    player_bboxes_by_frame: Optional[Sequence[Optional[Sequence[Tuple[float, float, float, float]]]]] = None,
    signatures: Optional[Sequence[FrameSignature]] = None,
    frame_size: Optional[Tuple[int, int]] = None,
    video_path: Optional[str] = None,
    frame_indices: Optional[Sequence[int]] = None,
    work_max_width: int = 640,
) -> PTZPipelineResult:
    """
    Ejecuta el pipeline completo de homografía PTZ en 4 etapas:
      1. Segmentación de tomas (Shot-Cut Detection).
      2. Pasada 1: Calibración global de la posición 3D fija del trípode (Xc, Yc, Zc).
      3. Pasada 2: Optimización por frame con warm-start, Distance Transform de líneas y LK de respaldo.
      4. Suavizado bidireccional 1D por toma continua y reconstrucción de H(t).

    Soporta dos modos:
      - En memoria: pasando `frames_bgr` directamente.
      - Streaming (bajo consumo de RAM para videos largos): pasando `frames_bgr=None`,
        `signatures` precalculadas, `video_path` y `frame_indices`.
    """
    n = len(frames_bgr) if frames_bgr is not None else len(detections_by_frame)
    if n == 0:
        return PTZPipelineResult(
            h_matrices=[],
            raw_ptz_params=[],
            smooth_ptz_params=[],
            segments=[],
            is_main_frame=np.zeros((0,), dtype=bool),
            cam_pos_cm=np.array(cfg.ptz.default_cam_pos_cm, dtype=np.float64),
            calib_rmse_px=float("inf"),
            calib_success=False,
        )

    if frames_bgr is not None:
        work_h, work_w = frames_bgr[0].shape[:2]
        fw, fh = frame_size if frame_size is not None else (work_w, work_h)
    else:
        if frame_size is None:
            raise ValueError("frame_size es obligatorio cuando frames_bgr es None (modo streaming).")
        fw, fh = frame_size
        if fw > work_max_width:
            work_w = work_max_width
            work_h = max(32, int(round(fh * (float(work_max_width) / float(fw)))))
        else:
            work_w, work_h = fw, fh

    box_sx = work_w / float(max(fw, 1))
    box_sy = work_h / float(max(fh, 1))
    filtered_dets = [_filter_border_detections(d, fw, fh, cfg.border_margin_px) for d in detections_by_frame]

    if signatures is not None:
        sigs = list(signatures)
    elif frames_bgr is not None:
        sigs = [compute_frame_signature(f, cfg.shot_cut) for f in frames_bgr]
    else:
        raise ValueError("signatures es obligatorio cuando frames_bgr es None (modo streaming).")
    kpt_counts: List[Optional[int]] = [
        len(d.pitch_pts) if d is not None else None
        for d in filtered_dets
    ]

    # 1) Segmentación de tomas
    segments, is_main_frame = detect_shot_cuts_from_signatures(
        sigs, kpt_counts_per_frame=kpt_counts, cfg=cfg.shot_cut
    )

    # 2) Pasada 1: Calibración global del estadio usando solo frames de cámara principal
    calib_indices: List[int] = []
    calib_pitch: List[np.ndarray] = []
    calib_frame: List[np.ndarray] = []
    calib_confs: List[np.ndarray] = []
    for idx in range(n):
        if not is_main_frame[idx]:
            continue
        det = filtered_dets[idx]
        if det is not None and len(det.pitch_pts) >= 4:
            calib_indices.append(idx)
            calib_pitch.append(det.pitch_pts)
            calib_frame.append(det.frame_pts)
            calib_confs.append(det.confs)

    calib_res = calibrate_global_stadium_ptz(
        frame_indices=calib_indices,
        pitch_pts_list=calib_pitch,
        frame_pts_list=calib_frame,
        confs_list=calib_confs,
        fw=fw,
        fh=fh,
        cfg=cfg.ptz,
    )
    cam_pos_cm = calib_res.cam_pos_cm

    # Muestreo de líneas teóricas de la cancha para refinamiento híbrido
    line_samples_cm = (
        build_pitch_line_samples(CONFIG, step_cm=cfg.line_refinement.sample_step_cm)
        if cfg.line_refinement.enabled
        else None
    )

    # 3) Pasada 2: Optimización por frame dentro de cada segmento de cámara principal
    # Pre-calcular exactamente qué frames necesitan imagen (solo huecos largos de YOLO para LK
    # o keyframes con pocos keypoints para Line Refinement), evitando decodificar y correr LK en ~85-90% del video.
    raw_ptz_params: List[Optional[PTZFrameParams]] = [None] * n
    lk_tracker = MaskedLKTracker(fw, fh, cfg.temporal, cfg.shot_cut, cfg.line_refinement)

    need_lk_mask = np.zeros(n, dtype=bool)
    need_line_mask = np.zeros(n, dtype=bool)
    lk_gap_thresh = max(8, 2 * max(1, int(cfg.yolo_stride)) + 2)

    for seg in segments:
        if not seg.is_main_camera:
            continue
        reliable_in_seg: List[int] = []
        for idx in range(seg.start_idx, seg.end_idx):
            det_i = filtered_dets[idx]
            n_k = len(det_i.pitch_pts) if det_i is not None else 0
            if n_k >= cfg.temporal.min_reliable_kpts:
                reliable_in_seg.append(idx)
                if (
                    cfg.line_refinement.enabled
                    and cfg.line_refinement.weight > 0.0
                    and n_k <= cfg.line_refinement.only_when_kpts_lte
                ):
                    need_line_mask[idx] = True

        if cfg.temporal.lk_enabled:
            if not reliable_in_seg:
                continue
            # Huecos internos largos sin keypoints YOLO confiables
            for r_i in range(len(reliable_in_seg) - 1):
                a_idx = reliable_in_seg[r_i]
                b_idx = reliable_in_seg[r_i + 1]
                if (b_idx - a_idx) >= lk_gap_thresh:
                    need_lk_mask[a_idx : b_idx + 1] = True
            # Cola final del segmento tras último keyframe YOLO si es larga
            last_rel = reliable_in_seg[-1]
            if (seg.end_idx - 1 - last_rel) >= lk_gap_thresh:
                need_lk_mask[last_rel : seg.end_idx] = True

    need_frame_mask = need_lk_mask | need_line_mask
    need_video_frames = bool(np.any(need_frame_mask))
    stream_cap: Optional[cv2.VideoCapture] = None
    stream_pos = 0
    if frames_bgr is None and need_video_frames and video_path is not None:
        stream_cap = cv2.VideoCapture(video_path)
        if not stream_cap.isOpened():
            stream_cap = None

    def _get_work_frame(seq_idx: int) -> Optional[np.ndarray]:
        nonlocal stream_pos
        if frames_bgr is not None:
            return frames_bgr[seq_idx]
        if stream_cap is None:
            return None
        target_fr = int(frame_indices[seq_idx]) if frame_indices is not None else seq_idx
        while stream_pos < target_fr:
            if not stream_cap.grab():
                return None
            stream_pos += 1
        if stream_pos != target_fr:
            return None
        ok, raw_f = stream_cap.read()
        stream_pos += 1
        if not ok or raw_f is None:
            return None
        if raw_f.shape[1] != work_w or raw_f.shape[0] != work_h:
            return cv2.resize(raw_f, (work_w, work_h), interpolation=cv2.INTER_AREA)
        return raw_f

    total_main = int(is_main_frame.sum())
    n_need_pix = int(need_frame_mask.sum())
    if total_main > 500:
        pct_pix = (100.0 * n_need_pix / max(1, total_main))
        print(
            f"[PTZ Pasada 2] Frames principales={total_main} | "
            f"Frames que requieren decodificación (LK/Lineas)={n_need_pix} ({pct_pix:.1f}%)",
            flush=True,
        )
    done_main = 0
    try:
        for seg in segments:
            if not seg.is_main_camera:
                continue
            lk_tracker.reset()
            prev_params: Optional[PTZFrameParams] = None
            last_lk_idx = -999

            for idx in range(seg.start_idx, seg.end_idx):
                use_lk_here = bool(need_lk_mask[idx])
                use_line_here = bool(need_line_mask[idx])
                frame = _get_work_frame(idx) if (use_lk_here or use_line_here) else None

                p_boxes_raw = (
                    player_bboxes_by_frame[idx]
                    if ((use_lk_here or use_line_here) and player_bboxes_by_frame is not None)
                    else None
                )
                p_boxes_work = (
                    [(x1 * box_sx, y1 * box_sy, x2 * box_sx, y2 * box_sy) for x1, y1, x2, y2 in p_boxes_raw]
                    if (use_line_here and p_boxes_raw and (box_sx != 1.0 or box_sy != 1.0))
                    else p_boxes_raw
                )
                det = filtered_dets[idx]
                n_kpts = len(det.pitch_pts) if det is not None else 0

                # Flujo óptico LK solo dentro de huecos largos de YOLO (ahorra ~85-90% de decodes y LK)
                lk_pred: Optional[PTZFrameParams] = None
                if use_lk_here and frame is not None:
                    if idx != last_lk_idx + 1:
                        lk_tracker.reset()
                    lk_pred, _ = lk_tracker.step(
                        frame,
                        prev_params,
                        player_bboxes_xyxy=p_boxes_raw,
                        skip_flow=(n_kpts >= 5),
                    )
                    last_lk_idx = idx

                # Usar warm-start de Pasada 1 si es frame calibrado, si no el último válido o LK
                warm_init = calib_res.frame_params.get(idx)
                if warm_init is None or not warm_init.valid:
                    warm_init = lk_pred if (lk_pred is not None and lk_pred.valid) else prev_params

                if n_kpts >= cfg.temporal.min_reliable_kpts and det is not None:
                    dist_map = (
                        compute_line_distance_map(
                            frame,
                            player_bboxes_xyxy=p_boxes_work,
                            line_cfg=cfg.line_refinement,
                            shot_cfg=cfg.shot_cut,
                        )
                        if (use_line_here and frame is not None)
                        else None
                    )
                    opt_p = optimize_frame_ptz(
                        cam_pos_cm=cam_pos_cm,
                        pitch_pts=det.pitch_pts,
                        frame_pts=det.frame_pts,
                        confs=det.confs,
                        fw=fw,
                        fh=fh,
                        cfg=cfg.ptz,
                        prev_params=warm_init,
                        dist_map=dist_map,
                        line_samples_cm=line_samples_cm,
                        line_cfg=cfg.line_refinement,
                    )

                    # Si falló desde warm_init pero hay suficientes keypoints, reintentar desde estimación fresca
                    if not opt_p.valid and warm_init is not None and n_kpts >= 4:
                        opt_fresh = optimize_frame_ptz(
                            cam_pos_cm=cam_pos_cm,
                            pitch_pts=det.pitch_pts,
                            frame_pts=det.frame_pts,
                            confs=det.confs,
                            fw=fw,
                            fh=fh,
                            cfg=cfg.ptz,
                            prev_params=None,
                            dist_map=dist_map,
                            line_samples_cm=line_samples_cm,
                            line_cfg=cfg.line_refinement,
                        )
                        if opt_fresh.valid:
                            opt_p = opt_fresh

                    # Detectar salto anómalo frente al flujo óptico LK
                    if (
                        opt_p.valid
                        and lk_pred is not None
                        and lk_pred.valid
                        and abs(opt_p.pan_deg - lk_pred.pan_deg) > 6.0
                        and n_kpts < 5
                    ):
                        opt_p = lk_pred

                    if not opt_p.valid and lk_pred is not None and lk_pred.valid:
                        opt_p = lk_pred

                    raw_ptz_params[idx] = opt_p
                    if opt_p.valid:
                        prev_params = opt_p
                elif lk_pred is not None and lk_pred.valid:
                    raw_ptz_params[idx] = lk_pred
                    prev_params = lk_pred
                elif prev_params is not None and prev_params.valid:
                    # Mantener último estado si no hay ni keypoints ni LK (se interpolará luego)
                    raw_ptz_params[idx] = PTZFrameParams(
                        pan_deg=prev_params.pan_deg,
                        tilt_deg=prev_params.tilt_deg,
                        focal_px=prev_params.focal_px,
                        roll_deg=prev_params.roll_deg,
                        valid=False,
                        source="hold",
                    )

                done_main += 1
                if total_main > 5000 and done_main % 5000 == 0:
                    print(f"[PTZ Pasada 2] Optimizados {done_main}/{total_main} frames principales...", flush=True)
    finally:
        if stream_cap is not None:
            stream_cap.release()

    # 4) Suavizado bidireccional 1D por segmento y reconstrucción de H(t)
    smooth_params, h_matrices = smooth_ptz_segments(
        raw_params=raw_ptz_params,
        segments=segments,
        cam_pos_cm=cam_pos_cm,
        fw=fw,
        fh=fh,
        ptz_cfg=cfg.ptz,
        tmp_cfg=cfg.temporal,
    )

    return PTZPipelineResult(
        h_matrices=h_matrices,
        raw_ptz_params=raw_ptz_params,
        smooth_ptz_params=smooth_params,
        segments=segments,
        is_main_frame=is_main_frame,
        cam_pos_cm=cam_pos_cm,
        calib_rmse_px=calib_res.calib_rmse_px,
        calib_success=calib_res.success,
    )
