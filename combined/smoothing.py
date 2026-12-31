"""Suavizado bidireccional de trayectorias 2D de jugadores en coordenadas métricas FIFA."""

from typing import Any, Optional
import numpy as np
from scipy.signal import medfilt, savgol_filter

from homography.geometry import ViewTransformer


def smooth_player_2d_tracks(
    players_by_f: dict[int, list[dict[str, Any]]],
    f2p_by_frame: dict[int, Optional[ViewTransformer]],
    fps: float = 30.0,
    min_track_frames: int = 12,
) -> dict[tuple[int, int], tuple[float, float]]:
    """
    Pre-proyecta a todos los jugadores al plano 2D (metros) y aplica suavizado bidireccional
    (mediana 5 + Savitzky-Golay) por `track_id` para eliminar parpadeo y vibración de pies.
    Retorna un mapa `(frame_idx, track_id) -> (xm_smooth, ym_smooth)`.
    """
    raw_tracks: dict[int, list[tuple[int, float, float]]] = {}
    for fr, p_list in players_by_f.items():
        vt = f2p_by_frame.get(fr)
        if vt is None or not p_list:
            continue
        feet_px = np.array([[p["cx"], p["foot_y"]] for p in p_list], dtype=np.float32)
        pts_m = vt.transform_points(feet_px) / 100.0
        for p, (xm, ym) in zip(p_list, pts_m):
            tid = int(p["track_id"])
            if tid >= 0 and np.isfinite(xm) and np.isfinite(ym):
                raw_tracks.setdefault(tid, []).append((fr, float(xm), float(ym)))

    eff_fps = max(float(fps), 15.0)
    sg_win = max(11, int(round(0.32 * eff_fps)) | 1)
    max_gap = max(8, int(round(0.30 * eff_fps)))
    smoothed: dict[tuple[int, int], tuple[float, float]] = {}

    for tid, pts in raw_tracks.items():
        if len(pts) < min_track_frames:
            continue
        pts.sort(key=lambda item: item[0])
        runs: list[list[tuple[int, float, float]]] = [[pts[0]]]
        for item in pts[1:]:
            if item[0] - runs[-1][-1][0] > max_gap:
                runs.append([item])
            else:
                runs[-1].append(item)

        for run in runs:
            n = len(run)
            frs = [r[0] for r in run]
            xs = np.array([r[1] for r in run], dtype=np.float64)
            ys = np.array([r[2] for r in run], dtype=np.float64)

            if n >= 5:
                xs = medfilt(xs, kernel_size=5)
                ys = medfilt(ys, kernel_size=5)

            win = min(sg_win, n if n % 2 == 1 else n - 1)
            if win >= 5:
                xs = savgol_filter(xs, window_length=win, polyorder=2, mode="interp")
                ys = savgol_filter(ys, window_length=win, polyorder=2, mode="interp")

            for fr, xm_s, ym_s in zip(frs, xs, ys):
                smoothed[(fr, tid)] = (float(xm_s), float(ym_s))

    return smoothed
