"""Carga y exportación de CSVs auxiliares para el pipeline combinado 2D."""

import csv
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np

from homography.geometry import ViewTransformer
from homography.ptz_pipeline import FrameKeypointDetections


def load_players_csv(csv_path: Path, is_clean: bool) -> dict[int, list[dict[str, Any]]]:
    """Carga detecciones de jugadores (crudas o postprocesadas) agrupadas por frame."""
    by_frame: dict[int, list[dict[str, Any]]] = {}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            by_frame.setdefault(fr, []).append({
                "track_id": int(row["track_id"]) if is_clean else -1,
                "class_id": int(row["class_id"]),
                "source": row["source"] if is_clean else "raw",
                "confidence": float(row["confidence"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
                "foot_y": float(row["y2"]),
            })
    return by_frame


def load_ball_csv(csv_path: Path, is_clean: bool) -> dict[int, dict[str, Any]]:
    """Carga detecciones de balón (crudas o limpias) indexadas por frame."""
    by_frame: dict[int, dict[str, Any]] = {}
    with open(csv_path, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            conf = float(row["confidence"])
            if not is_clean and fr in by_frame and conf <= by_frame[fr]["confidence"]:
                continue
            by_frame[fr] = {
                "source": row["source"] if is_clean else "raw",
                "confidence": conf,
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
            }
    return by_frame


def export_ptz_homography_csvs(
    homo_metrics_csv: Path,
    homo_corr_csv: Path,
    frame_indices: Sequence[int],
    kpt_dets: Sequence[Optional[FrameKeypointDetections]],
    h_p2f_by_frame: dict[int, Optional[np.ndarray]],
    f2p_by_frame: dict[int, Optional[ViewTransformer]],
) -> int:
    """Exporta métricas de homografía PTZ reutilizando `f2p_by_frame` ya invertido."""
    valid_count = 0
    with (
        open(homo_metrics_csv, mode="a", newline="", encoding="utf-8") as f_h_metrics,
        open(homo_corr_csv, mode="a", newline="", encoding="utf-8") as f_h_corr,
    ):
        w_h_metrics = csv.writer(f_h_metrics)
        w_h_corr = csv.writer(f_h_corr)
        for f_idx, det in zip(frame_indices, kpt_dets):
            h_mat = h_p2f_by_frame.get(f_idx)
            f2p = f2p_by_frame.get(f_idx)
            if h_mat is None or f2p is None:
                continue
            valid_count += 1
            if det is None or len(det.frame_pts) == 0:
                continue
            p2f = ViewTransformer.from_matrix(h_mat)
            proj_px = p2f.transform_points(det.pitch_pts)
            est_cm = f2p.transform_points(det.frame_pts)
            n_kpts = len(det.labels)
            for i, kpt_id in enumerate(det.labels):
                rx_m, ry_m = det.pitch_pts[i, 0] / 100.0, det.pitch_pts[i, 1] / 100.0
                ex_m, ey_m = est_cm[i, 0] / 100.0, est_cm[i, 1] / 100.0
                dist_m = float(np.hypot(rx_m - ex_m, ry_m - ey_m))
                diff_px = float(np.hypot(det.frame_pts[i, 0] - proj_px[i, 0], det.frame_pts[i, 1] - proj_px[i, 1]))
                w_h_metrics.writerow([
                    f_idx, kpt_id,
                    f"{det.frame_pts[i, 0]:.2f}", f"{det.frame_pts[i, 1]:.2f}",
                    f"{proj_px[i, 0]:.2f}", f"{proj_px[i, 1]:.2f}",
                    f"{det.confs[i]:.4f}",
                    f"{rx_m:.3f}", f"{ry_m:.3f}",
                    f"{ex_m:.3f}", f"{ey_m:.3f}",
                    f"{dist_m:.3f}",
                ])
                w_h_corr.writerow([
                    f_idx, kpt_id, "aceptado", "ptz_ok", 1,
                    f"{det.confs[i]:.4f}",
                    f"{det.frame_pts[i, 0]:.2f}", f"{det.frame_pts[i, 1]:.2f}",
                    f"{proj_px[i, 0]:.2f}", f"{proj_px[i, 1]:.2f}",
                    f"{diff_px:.2f}",
                    f"{rx_m:.3f}", f"{ry_m:.3f}",
                    f"{ex_m:.3f}", f"{ey_m:.3f}",
                    f"{dist_m:.3f}",
                    n_kpts, 0,
                ])
    return valid_count
