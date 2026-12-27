"""Módulo 1: Cinemática compensada por movimiento de cámara y detector de toques en espacio de píxeles."""

from typing import Optional
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from events.camera_context import CameraContext, compute_interframe_homography, warp_point_2d
from events.config import EventDetectionConfig
from events.schemas import BallFrameState, ContactZone, PlayerFrameState, TouchCandidate, TouchKind

_GOAL_POSTS_M: tuple[tuple[float, float], ...] = (
    (0.0, 30.34),
    (0.0, 37.66),
    (105.0, 30.34),
    (105.0, 37.66),
)


def compute_compensated_ball_states(
    ball_raw_by_frame: dict[int, dict],
    ball_2d_by_frame: dict[int, dict],
    cam_ctx: CameraContext,
    cfg: EventDetectionConfig,
) -> dict[int, BallFrameState]:
    """
    Construye `BallFrameState` por frame calculando velocidad y aceleración del balón en píxeles
    compensadas por movimiento de cámara (H_{t-1->t}) dentro de cada segmento continuo.
    """
    all_frames = sorted(set(ball_raw_by_frame.keys()) | set(ball_2d_by_frame.keys()))
    if not all_frames:
        return {}

    eff_fps = max(float(cam_ctx.fps), 15.0)
    states: dict[int, BallFrameState] = {}

    # Agrupar por segmento de cámara principal para nunca derivar a través de un corte
    seg_frames: dict[int, list[int]] = {}
    for fr in all_frames:
        seg_id, is_main = cam_ctx.segment_for_frame(fr)
        if not is_main:
            b2 = ball_2d_by_frame.get(fr) or ball_raw_by_frame.get(fr)
            if b2 is None:
                continue
            states[fr] = BallFrameState(
                frame=fr,
                cx_px=float(b2["cx"]),
                cy_px=float(b2["cy"]),
                bbox_wh=(float(b2.get("width", 10.0)), float(b2.get("height", 10.0))),
                pitch_xy_m=b2.get("pitch_m"),
                raw_pitch_xy_m=b2.get("raw_pitch_m"),
                vel_comp_px_s=(0.0, 0.0),
                accel_comp_px_s2=0.0,
                angle_change_deg=0.0,
                is_aerial=bool(b2.get("source") == "aerial_proj"),
                arc_id=int(b2.get("arc_id", -1)),
                z_norm=float(b2.get("z_norm", 0.0)),
                confidence=float(b2.get("confidence", 0.0)),
                source=str(b2.get("source", "observed")),
                h_valid=False,
                segment_id=seg_id,
                is_main_camera=False,
            )
            continue
        seg_frames.setdefault(seg_id, []).append(fr)

    sg_win = max(5, int(round(cfg.vel_smooth_window_s * eff_fps)) | 1)

    for seg_id, frs in seg_frames.items():
        frs.sort()
        # Dividir en sub-tramos sin huecos largos (> 5 frames)
        runs: list[list[int]] = [[frs[0]]]
        for fr in frs[1:]:
            if fr - runs[-1][-1] > 5:
                runs.append([fr])
            else:
                runs[-1].append(fr)

        for run in runs:
            n = len(run)
            vx = np.zeros(n, dtype=np.float64)
            vy = np.zeros(n, dtype=np.float64)

            for i in range(1, n):
                f_prev, f_curr = run[i - 1], run[i]
                dt_s = max(1, f_curr - f_prev) / eff_fps
                b_prev = ball_raw_by_frame.get(f_prev) or ball_2d_by_frame[f_prev]
                b_curr = ball_raw_by_frame.get(f_curr) or ball_2d_by_frame[f_curr]
                p_prev = (float(b_prev["cx"]), float(b_prev["cy"]))
                p_curr = (float(b_curr["cx"]), float(b_curr["cy"]))

                h_prev = cam_ctx.nearest_valid_h(f_prev, max_offset=2)
                h_curr = cam_ctx.nearest_valid_h(f_curr, max_offset=2)
                h_delta = compute_interframe_homography(h_prev, h_curr)
                p_prev_comp = warp_point_2d(p_prev, h_delta) if h_delta is not None else p_prev
                if p_prev_comp is None:
                    p_prev_comp = p_prev

                vx[i] = (p_curr[0] - p_prev_comp[0]) / dt_s
                vy[i] = (p_curr[1] - p_prev_comp[1]) / dt_s

            if n >= 2:
                vx[0], vy[0] = vx[1], vy[1]

            win = min(sg_win, n if n % 2 == 1 else n - 1)
            if win >= 5:
                vx_s = savgol_filter(vx, window_length=win, polyorder=2, mode="interp")
                vy_s = savgol_filter(vy, window_length=win, polyorder=2, mode="interp")
            else:
                vx_s, vy_s = vx, vy

            accel = np.zeros(n, dtype=np.float64)
            ang_deg = np.zeros(n, dtype=np.float64)
            for i in range(1, n):
                dt_s = max(1, run[i] - run[i - 1]) / eff_fps
                dvx = vx_s[i] - vx_s[i - 1]
                dvy = vy_s[i] - vy_s[i - 1]
                accel[i] = float(np.hypot(dvx, dvy)) / dt_s

                s0 = float(np.hypot(vx_s[i - 1], vy_s[i - 1]))
                s1 = float(np.hypot(vx_s[i], vy_s[i]))
                if s0 >= cfg.min_speed_for_angle_px_s and s1 >= cfg.min_speed_for_angle_px_s:
                    cos_a = float(np.clip((vx_s[i - 1] * vx_s[i] + vy_s[i - 1] * vy_s[i]) / (s0 * s1), -1.0, 1.0))
                    ang_deg[i] = float(np.rad2deg(np.arccos(cos_a)))

            for i, fr in enumerate(run):
                b2 = ball_2d_by_frame.get(fr) or ball_raw_by_frame[fr]
                b_raw = ball_raw_by_frame.get(fr) or b2
                h_ok = cam_ctx.h_p2f_by_frame.get(fr) is not None
                states[fr] = BallFrameState(
                    frame=fr,
                    cx_px=float(b_raw["cx"]),
                    cy_px=float(b_raw["cy"]),
                    bbox_wh=(float(b_raw.get("width", 10.0)), float(b_raw.get("height", 10.0))),
                    pitch_xy_m=b2.get("pitch_m"),
                    raw_pitch_xy_m=b2.get("raw_pitch_m"),
                    vel_comp_px_s=(float(vx_s[i]), float(vy_s[i])),
                    accel_comp_px_s2=float(accel[i]),
                    angle_change_deg=float(ang_deg[i]),
                    is_aerial=bool(b2.get("source") == "aerial_proj"),
                    arc_id=int(b2.get("arc_id", -1)),
                    z_norm=float(b2.get("z_norm", 0.0)),
                    confidence=float(b2.get("confidence", 0.0)),
                    source=str(b2.get("source", "observed")),
                    h_valid=h_ok,
                    segment_id=seg_id,
                    is_main_camera=True,
                )

    return states


def _player_contact_distance(
    ball_px: tuple[float, float],
    player: PlayerFrameState,
) -> tuple[float, ContactZone]:
    """Calcula la distancia en píxeles del balón a las zonas de contacto (pies, cabeza, torso) de la bbox."""
    bx, by = ball_px
    x1, y1, x2, y2 = player.bbox_xyxy
    h = player.height_px

    # Distancia a los pies
    d_foot = float(np.hypot(bx - player.foot_px[0], by - player.foot_px[1]))
    # Distancia a la cabeza
    d_head = float(np.hypot(bx - player.head_px[0], by - player.head_px[1]))
    # Distancia al rectángulo de la bbox del cuerpo
    dx_box = max(x1 - bx, 0.0, bx - x2)
    dy_box = max(y1 - by, 0.0, by - y2)
    d_box = float(np.hypot(dx_box, dy_box))

    if d_foot <= d_head and d_foot <= d_box + 0.15 * h:
        return d_foot, "FOOT"
    if d_head < d_foot and d_head <= d_box + 0.15 * h:
        return d_head, "HEAD"
    return d_box, "BODY"


def detect_touches(
    ball_states: dict[int, BallFrameState],
    players_by_frame: dict[int, list[PlayerFrameState]],
    fps: float,
    cfg: EventDetectionConfig,
) -> list[TouchCandidate]:
    """
    Detecta picos cinemáticos del balón y los clasifica en:
      - `PLAYER_TOUCH`: contacto validado con un jugador (pies/cabeza/cuerpo) en píxeles (+2D).
      - `POST_REBOUND`: rebote cerca de los postes sin contacto humano.
      - `GROUND_BOUNCE`: bote en el césped sin jugador cercano (inversión vertical vy + -> -).
    """
    if not ball_states:
        return []

    eff_fps = max(float(fps), 15.0)
    min_sep_frames = max(3, int(round(cfg.min_touch_sep_s * eff_fps)))

    # Procesar por segmento de cámara principal
    by_seg: dict[int, list[int]] = {}
    for fr, bs in ball_states.items():
        if bs.is_main_camera:
            by_seg.setdefault(bs.segment_id, []).append(fr)

    touches: list[TouchCandidate] = []
    next_id = 1

    for seg_id, frs in sorted(by_seg.items()):
        frs.sort()
        n = len(frs)
        if n < 5:
            continue

        acc_arr = np.array([ball_states[f].accel_comp_px_s2 for f in frs], dtype=np.float64)
        ang_arr = np.array([ball_states[f].angle_change_deg for f in frs], dtype=np.float64)

        peaks_acc, _ = find_peaks(acc_arr, height=cfg.accel_peak_thresh_px_s2, distance=min_sep_frames)
        peaks_ang, _ = find_peaks(ang_arr, height=cfg.angle_peak_thresh_deg, distance=min_sep_frames)

        # Combinar picos y aplicar supresión no máxima temporal (min_sep_frames)
        raw_peaks = sorted(set(peaks_acc.tolist()) | set(peaks_ang.tolist()))
        merged_peaks: list[int] = []
        for idx in raw_peaks:
            score = acc_arr[idx] / max(cfg.accel_peak_thresh_px_s2, 1.0) + ang_arr[idx] / max(cfg.angle_peak_thresh_deg, 1.0)
            if merged_peaks and (frs[idx] - frs[merged_peaks[-1]]) < min_sep_frames:
                prev_idx = merged_peaks[-1]
                prev_score = acc_arr[prev_idx] / max(cfg.accel_peak_thresh_px_s2, 1.0) + ang_arr[prev_idx] / max(cfg.angle_peak_thresh_deg, 1.0)
                if score > prev_score:
                    merged_peaks[-1] = idx
            else:
                merged_peaks.append(idx)

        for idx in merged_peaks:
            fr = frs[idx]
            bs = ball_states[fr]
            # Si el balón está alto en vuelo aéreo (z_norm > 0.22), ningún jugador en el suelo
            # puede tocarlo: evita falsos toques/pases en el aire cuando cruza sobre jugadores.
            if bs.is_aerial and bs.z_norm > 0.22:
                continue

            vel_before = ball_states[frs[max(0, idx - 2)]].vel_comp_px_s
            vel_after = ball_states[frs[min(n - 1, idx + 2)]].vel_comp_px_s
            spd_before = float(np.hypot(*vel_before))
            spd_after = float(np.hypot(*vel_after))

            # Buscar jugador más cercano en ventana [fr - W .. fr + W] combinando px + 2D
            # para evitar que un defensor detrás en perspectiva robe el toque al poseedor real.
            best_player: Optional[PlayerFrameState] = None
            best_score = float("inf")
            best_dist_px = float("inf")
            best_dist_m: Optional[float] = None
            best_zone: ContactZone = "NONE"
            best_radius_px = cfg.contact_radius_max_px
            nearby_teams: set[int] = set()

            for df in range(-cfg.contact_window_frames, cfg.contact_window_frames + 1):
                f_chk = fr + df
                b_chk = ball_states.get(f_chk)
                if b_chk is None:
                    continue
                for p in players_by_frame.get(f_chk, []):
                    if p.team_id not in (0, 1):
                        continue
                    d_px, zone = _player_contact_distance((b_chk.cx_px, b_chk.cy_px), p)
                    rad_px = float(np.clip(cfg.contact_radius_rel_h * p.height_px, cfg.contact_radius_min_px, cfg.contact_radius_max_px))
                    d_m: Optional[float] = None
                    if b_chk.pitch_xy_m is not None and p.pitch_xy_m is not None:
                        d_m = float(np.hypot(b_chk.pitch_xy_m[0] - p.pitch_xy_m[0], b_chk.pitch_xy_m[1] - p.pitch_xy_m[1]))
                    if d_px <= rad_px or (d_m is not None and d_m <= cfg.contact_max_dist_m and d_px <= rad_px * 1.4):
                        nearby_teams.add(p.team_id)
                        score = (d_px / max(rad_px, 1.0)) + (0.65 * (d_m / max(cfg.contact_max_dist_m, 0.5)) if d_m is not None else 0.0)
                        if score < best_score:
                            best_score = score
                            best_dist_px = d_px
                            best_dist_m = d_m
                            best_player = p
                            best_zone = zone
                            best_radius_px = rad_px

            kind: TouchKind = "UNKNOWN"
            conf = 0.5
            if best_player is not None:
                kind = "PLAYER_TOUCH"
                prox_score = max(0.0, 1.0 - best_dist_px / max(best_radius_px * 1.4, 1.0))
                kin_score = min(1.0, (bs.accel_comp_px_s2 / max(cfg.accel_peak_thresh_px_s2, 1.0)) * 0.5 + (bs.angle_change_deg / 90.0) * 0.5)
                conf = float(np.clip(0.5 * prox_score + 0.5 * kin_score, 0.25, 0.99))
            else:
                # Si está en medio del ápice aéreo sin jugador cerca, ignorar (es curvatura de cámara/parábola)
                if bs.is_aerial and bs.z_norm > 0.30:
                    continue
                # Revisar rebote en poste
                is_post = False
                if bs.pitch_xy_m is not None:
                    for gx, gy in _GOAL_POSTS_M:
                        if float(np.hypot(bs.pitch_xy_m[0] - gx, bs.pitch_xy_m[1] - gy)) <= cfg.post_rebound_radius_m:
                            is_post = True
                            break
                if is_post:
                    kind = "POST_REBOUND"
                    conf = 0.75
                elif vel_before[1] > cfg.bounce_min_vy_flip_px_s and vel_after[1] < -cfg.bounce_min_vy_flip_px_s * 0.5:
                    kind = "GROUND_BOUNCE"
                    conf = 0.70
                else:
                    continue

            nearby_opp = max(0, len(nearby_teams) - 1) if best_player is not None else 0
            touches.append(
                TouchCandidate(
                    touch_id=next_id,
                    frame=fr,
                    segment_id=seg_id,
                    kind=kind,
                    ball_px=(bs.cx_px, bs.cy_px),
                    ball_pitch_m=bs.pitch_xy_m,
                    accel_peak_px_s2=bs.accel_comp_px_s2,
                    angle_change_deg=bs.angle_change_deg,
                    speed_before_px_s=spd_before,
                    speed_after_px_s=spd_after,
                    player_track_id=best_player.track_id if best_player is not None else None,
                    player_team_id=best_player.team_id if best_player is not None else None,
                    player_is_gk=best_player.is_goalkeeper if best_player is not None else False,
                    contact_zone=best_zone,
                    dist_to_player_px=round(best_dist_px, 2) if np.isfinite(best_dist_px) else 999.0,
                    dist_to_player_m=round(best_dist_m, 3) if best_dist_m is not None else None,
                    nearby_opponent_count=nearby_opp,
                    confidence=round(conf, 3),
                )
            )
            next_id += 1

    return touches
