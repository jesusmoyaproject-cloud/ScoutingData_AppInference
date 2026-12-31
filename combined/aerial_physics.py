"""Física y detección de trayectorias aéreas del balón para proyección 2D en el suelo."""

from typing import Any, Optional
import cv2
import numpy as np

from homography.geometry import ViewTransformer


def project_px_to_m(vt_f2p: Optional[ViewTransformer], x_px: float, y_px: float) -> Optional[np.ndarray]:
    """Proyecta un punto (x_px, y_px) en imagen a metros (x_m, y_m) sobre la cancha FIFA."""
    if vt_f2p is None:
        return None
    pt_cm = vt_f2p.transform_points(np.array([[x_px, y_px]], dtype=np.float32))[0]
    if not np.all(np.isfinite(pt_cm)):
        return None
    return (pt_cm / 100.0).astype(np.float32)


def detect_aerial_arcs(
    ball_by_f: dict[int, dict[str, Any]],
    f2p_by_frame: Optional[dict[int, Optional[ViewTransformer]]] = None,
    fps: float = 30.0,
    min_rise_px: float = 28.0,
    min_vert_speed_px_s: float = 28.0,
    min_total_speed_px_s: float = 50.0,
    min_dur_s: float = 0.30,
    max_dur_s: float = 7.5,
    min_parabola_r2: float = 0.62,
    min_pitch_dist_m: float = 5.0,
    min_pitch_bow_y_m: float = 2.5,
) -> list[tuple[int, int, str]]:
    """
    Detecta trayectorias aéreas reales del balón para proyectarlas en línea recta en 2D:
      0) Parábolas divididas en el ápice (`stitched_parabola`).
      1) Parábolas cerradas dentro de un tramo continuo (`closed`).
      2) Remates/despejes ascendentes abiertos (`open_shot`).
    """
    if len(ball_by_f) < 15:
        return []

    eff_fps = max(float(fps), 15.0)
    min_dur = max(10, int(round(min_dur_s * eff_fps)))
    max_dur = max(60, int(round(max_dur_s * eff_fps)))
    max_half = max(40, int(round(4.0 * eff_fps)))
    max_open_dur = max(30, int(round(2.5 * eff_fps)))
    max_stitch_gap = max(25, int(round(2.5 * eff_fps)))
    min_vert_speed = min_vert_speed_px_s / eff_fps
    min_total_speed = min_total_speed_px_s / eff_fps
    win = max(7, int(round(0.25 * eff_fps)))
    max_run_gap = max(12, int(round(0.35 * eff_fps)))

    frames = sorted(ball_by_f.keys())
    runs: list[list[int]] = [[frames[0]]]
    for fr in frames[1:]:
        if fr - runs[-1][-1] > max_run_gap:
            runs.append([fr])
        else:
            runs[-1].append(fr)

    kernel = np.ones(9, dtype=np.float64) / 9.0
    run_info: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
    for run in runs:
        f_arr = np.array(run, dtype=np.float64)
        cx_arr = np.array([ball_by_f[f]["cx"] for f in run], dtype=np.float64)
        cy_arr = np.array([ball_by_f[f]["cy"] for f in run], dtype=np.float64)
        all_f = np.arange(run[0], run[-1] + 1, dtype=np.float64)
        cx_full = np.interp(all_f, f_arr, cx_arr)
        cy_full = np.interp(all_f, f_arr, cy_arr)
        cx_smooth = np.convolve(np.pad(cx_full, 4, mode="edge"), kernel, mode="valid")
        cy_smooth = np.convolve(np.pad(cy_full, 4, mode="edge"), kernel, mode="valid")

        px_m_full: Optional[np.ndarray] = None
        py_m_full: Optional[np.ndarray] = None
        if f2p_by_frame is not None:
            valid_f_m: list[float] = []
            valid_x_m: list[float] = []
            valid_y_m: list[float] = []
            for f in run:
                pm = project_px_to_m(f2p_by_frame.get(f), ball_by_f[f]["cx"], ball_by_f[f]["cy"])
                if pm is not None:
                    valid_f_m.append(float(f))
                    valid_x_m.append(float(pm[0]))
                    valid_y_m.append(float(pm[1]))
            if len(valid_f_m) >= 5:
                px_m_full = np.interp(all_f, np.array(valid_f_m), np.array(valid_x_m))
                py_m_full = np.interp(all_f, np.array(valid_f_m), np.array(valid_y_m))

        run_info.append((run, all_f, cx_smooth, cy_smooth, px_m_full, py_m_full))

    arcs: list[tuple[int, int, str]] = []

    for r_i in range(len(run_info) - 1):
        run1, af1, _, cy1, _, _ = run_info[r_i]
        run2, af2, _, cy2, _, _ = run_info[r_i + 1]
        gap = int(run2[0] - run1[-1])
        if gap > max_stitch_gap or len(af1) < min_dur or len(af2) < min_dur:
            continue

        n1 = len(af1)
        s1 = n1 - 1
        while s1 > 0 and (n1 - 1 - s1) < max_half:
            if cy1[s1 - 1] < cy1[s1] - 0.15 and (cy1[s1] - cy1[-1]) >= 45.0:
                break
            s1 -= 1
        rise1 = float(cy1[s1] - cy1[-1])

        n2 = len(af2)
        e2 = 0
        while e2 < n2 - 1 and e2 < max_half:
            if cy2[e2 + 1] < cy2[e2] - 0.15 and (cy2[e2] - cy2[0]) >= 45.0:
                break
            e2 += 1
        drop2 = float(cy2[e2] - cy2[0])

        if rise1 >= 45.0 and drop2 >= 45.0:
            v1 = rise1 / max(1, n1 - 1 - s1)
            v2 = drop2 / max(1, e2)
            if v1 >= min_vert_speed and v2 >= min_vert_speed:
                fs = min(run1, key=lambda fr: abs(fr - int(af1[s1])))
                fe = min(run2, key=lambda fr: abs(fr - int(af2[e2])))
                if fe > fs and not any(not (fe < a[0] or fs > a[1]) for a in arcs):
                    arcs.append((fs, fe, "stitched_parabola"))

    for run, all_f, cx_smooth, cy_smooth, px_m_full, py_m_full in run_info:
        n = len(all_f)
        if n < min_dur:
            continue

        i = win
        while i < n - win:
            if cy_smooth[i] <= np.min(cy_smooth[i - win : i + win + 1]):
                vx_apex = float(cx_smooth[min(n - 1, i + 4)] - cx_smooth[max(0, i - 4)])
                s = i - 1
                while s > 0 and (i - s) < max_half:
                    if cy_smooth[s - 1] < cy_smooth[s] - 0.15 and (cy_smooth[s] - cy_smooth[i]) >= min_rise_px:
                        break
                    if abs(vx_apex) > 3.0 and (i - s) >= win:
                        vx_loc = float(cx_smooth[s + 2] - cx_smooth[max(0, s - 2)])
                        if vx_loc * vx_apex < -2.0 and (cy_smooth[s] - cy_smooth[i]) >= min_rise_px:
                            break
                    s -= 1

                e = i + 1
                while e < n - 1 and (e - i) < max_half:
                    if cy_smooth[e + 1] < cy_smooth[e] - 0.15 and (cy_smooth[e] - cy_smooth[i]) >= min_rise_px:
                        break
                    if abs(vx_apex) > 3.0 and (e - i) >= win:
                        vx_loc = float(cx_smooth[min(n - 1, e + 2)] - cx_smooth[e - 2])
                        if vx_loc * vx_apex < -2.0 and (cy_smooth[e] - cy_smooth[i]) >= min_rise_px:
                            break
                    e += 1

                dur = e - s
                rise_up = float(cy_smooth[s] - cy_smooth[i])
                drop_down = float(cy_smooth[e] - cy_smooth[i])
                if (
                    min_dur <= dur <= max_dur
                    and rise_up >= min_rise_px
                    and drop_down >= min_rise_px
                    and (rise_up / max(1, i - s)) >= min_vert_speed
                    and (drop_down / max(1, e - i)) >= min_vert_speed
                ):
                    t = np.arange(dur + 1, dtype=np.float64)
                    seg_y = cy_smooth[s : e + 1]
                    coeffs = np.polyfit(t, seg_y, 2)
                    pred_y = np.polyval(coeffs, t)
                    ss_res = float(np.sum((seg_y - pred_y) ** 2))
                    ss_tot = float(np.sum((seg_y - np.mean(seg_y)) ** 2))
                    r2 = 1.0 - ss_res / max(ss_tot, 1e-6)
                    med_spd = float(np.median(np.hypot(np.diff(cx_smooth[s : e + 1]), np.diff(cy_smooth[s : e + 1]))))

                    pitch_ok = True
                    if px_m_full is not None and py_m_full is not None:
                        dist_m = float(np.hypot(px_m_full[e] - px_m_full[s], py_m_full[e] - py_m_full[s]))
                        u = t / float(dur)
                        lin_y = py_m_full[s] + u * (py_m_full[e] - py_m_full[s])
                        bow_y_m = float(np.min(py_m_full[s : e + 1] - lin_y))
                        pitch_ok = (dist_m >= min_pitch_dist_m) and (bow_y_m <= -min_pitch_bow_y_m)

                    if coeffs[0] > 0.0 and r2 >= min_parabola_r2 and med_spd >= min_total_speed and pitch_ok:
                        f_start, f_end = int(all_f[s]), int(all_f[e])
                        near_s = min(run, key=lambda fr: abs(fr - f_start))
                        near_e = min(run, key=lambda fr: abs(fr - f_end))
                        if near_e > near_s and not any(not (near_e < a[0] or near_s > a[1]) for a in arcs):
                            arcs.append((near_s, near_e, "closed"))
                            i = e + win
                            continue
            i += 1

        end_idx = n - 1
        s = end_idx - 1
        while s > 0 and (end_idx - s) < max_open_dur:
            step_dy = cy_smooth[s] - cy_smooth[s + 1]
            step_spd = float(np.hypot(cx_smooth[s + 1] - cx_smooth[s], cy_smooth[s + 1] - cy_smooth[s]))
            if step_dy < -0.5 or (step_spd < min_total_speed * 0.5 and (cy_smooth[s] - cy_smooth[end_idx]) >= 60.0):
                break
            s -= 1

        dur_open = end_idx - s
        rise_open = float(cy_smooth[s] - cy_smooth[end_idx])
        if min_dur <= dur_open <= max_open_dur and rise_open >= 60.0:
            v_up = rise_open / max(1, dur_open)
            med_spd = float(np.median(np.hypot(np.diff(cx_smooth[s : end_idx + 1]), np.diff(cy_smooth[s : end_idx + 1]))))
            if v_up >= (50.0 / eff_fps) and med_spd >= (130.0 / eff_fps):
                f_start, f_end = int(all_f[s]), int(all_f[end_idx])
                near_s = min(run, key=lambda fr: abs(fr - f_start))
                near_e = min(run, key=lambda fr: abs(fr - f_end))
                if near_e > near_s and not any(not (near_e < a[0] or near_s > a[1]) for a in arcs):
                    arcs.append((near_s, near_e, "open_shot"))

    arcs.sort(key=lambda item: item[0])
    return arcs


def flatten_ball_for_2d(
    ball_by_f: dict[int, dict[str, Any]],
    f2p_by_frame: dict[int, Optional[ViewTransformer]],
    fps: float = 30.0,
    cam_pos_cm: Optional[np.ndarray] = None,
    approx_focal_px: float = 1500.0,
) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int, str]]]:
    """
    Proyecta parábolas aéreas (cerradas, partidas en ápice y remates abiertos) en línea recta 2D.
    Para `open_shot`, corrige el paralaje de altura Z > 0 usando la posición 3D de cámara (Xc, Yc, Zc).
    """
    arcs = detect_aerial_arcs(ball_by_f, f2p_by_frame=f2p_by_frame, fps=fps)
    proj: dict[int, dict[str, Any]] = {f: dict(v, z_norm=0.0, pitch_m=None, arc_id=-1) for f, v in ball_by_f.items()}

    cam_m = (np.asarray(cam_pos_cm, dtype=np.float64) / 100.0) if cam_pos_cm is not None else np.array([52.5, 105.0, 20.0])

    for arc_idx, (f_start, f_end, arc_kind) in enumerate(arcs):
        b0, b1 = ball_by_f[f_start], ball_by_f[f_end]
        p0_m = project_px_to_m(f2p_by_frame.get(f_start), b0["cx"], b0["cy"])
        p1_m = project_px_to_m(f2p_by_frame.get(f_end), b1["cx"], b1["cy"])

        if arc_kind == "open_shot" and p0_m is not None and p1_m is not None and cam_m[2] > 3.0:
            rise_px = max(0.0, float(b0["cy"]) - float(b1["cy"]))
            dist_cam_m = float(np.linalg.norm([float(p0_m[0]) - cam_m[0], float(p0_m[1]) - cam_m[1], -cam_m[2]]))
            z_est_m = float(np.clip(rise_px * dist_cam_m / max(approx_focal_px, 400.0), 2.0, min(9.5, 0.42 * cam_m[2])))
            alpha = z_est_m / float(cam_m[2])
            p1_m = np.array(
                [
                    (1.0 - alpha) * float(p1_m[0]) + alpha * float(cam_m[0]),
                    (1.0 - alpha) * float(p1_m[1]) + alpha * float(cam_m[1]),
                ],
                dtype=np.float32,
            )

        both_m_valid = p0_m is not None and p1_m is not None

        span = max(1, f_end - f_start)
        for f in range(f_start, f_end + 1):
            u = (f - f_start) / span
            z_norm = float(u) if arc_kind == "open_shot" else float(4.0 * u * (1.0 - u))
            base_b = ball_by_f.get(f, b0)
            entry = dict(base_b, source="aerial_proj", z_norm=z_norm, pitch_m=None, arc_id=arc_idx)
            if both_m_valid:
                xm = float(p0_m[0] + u * (p1_m[0] - p0_m[0]))
                ym = float(p0_m[1] + u * (p1_m[1] - p0_m[1]))
                entry["pitch_m"] = (xm, ym)
            else:
                entry["cx"] = float(b0["cx"] + u * (b1["cx"] - b0["cx"]))
                entry["cy"] = float(b0["cy"] + u * (b1["cy"] - b0["cy"]))
            proj[f] = entry

    return proj, arcs


def draw_aerial_drop_lines(
    annotated: np.ndarray,
    aerial_trail_px: list[tuple[tuple[float, float], tuple[float, float]]],
) -> None:
    """Dibuja líneas verticales verdes desde el balón aéreo hasta su sombra en el césped."""
    if not aerial_trail_px:
        return

    n = len(aerial_trail_px)
    step = max(1, n // 14)
    for k in range(0, n - 1, step):
        (bx, by), (sx, sy) = aerial_trail_px[k]
        p_ball = (int(round(bx)), int(round(by)))
        p_shad = (int(round(sx)), int(round(sy)))
        alpha = 0.25 + 0.55 * (k / max(1, n - 1))
        col = (int(50 * alpha), int(235 * alpha), int(70 * alpha))
        cv2.line(annotated, p_ball, p_shad, col, 1, cv2.LINE_AA)
        cv2.circle(annotated, p_ball, 3, col, -1, cv2.LINE_AA)

    (bx, by), (sx, sy) = aerial_trail_px[-1]
    p_ball = (int(round(bx)), int(round(by)))
    p_shad = (int(round(sx)), int(round(sy)))
    neon_green = (70, 255, 70)
    cv2.line(annotated, p_ball, p_shad, neon_green, 2, cv2.LINE_AA)
    cv2.circle(annotated, p_ball, 7, neon_green, 2, cv2.LINE_AA)
    cv2.ellipse(annotated, p_shad, (14, 6), 0, 0, 360, neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0] - 18, p_shad[1]), (p_shad[0] - 10, p_shad[1]), neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0] + 10, p_shad[1]), (p_shad[0] + 18, p_shad[1]), neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0], p_shad[1] - 9), (p_shad[0], p_shad[1] - 4), neon_green, 2, cv2.LINE_AA)
    cv2.line(annotated, (p_shad[0], p_shad[1] + 4), (p_shad[0], p_shad[1] + 9), neon_green, 2, cv2.LINE_AA)
