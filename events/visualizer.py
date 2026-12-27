"""Herramienta de depuración visual de eventos: picos cinemáticos, FSM, vectores de pase y cono de remate."""

from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from common.video_reader import ThreadedOpenCVReader
from events.camera_context import CameraContext
from events.config import EventDetectionConfig
from events.schemas import BallFrameState, MatchEvent, PossessionState, TouchCandidate
from homography.geometry import project_h
from homography.infer import ThreadedVideoWriter
from homography.pitch_config import CONFIG


def _draw_mini_pitch(w: int = 420, h: int = 272) -> np.ndarray:
    img = np.full((h, w, 3), (252, 252, 250), dtype=np.uint8)
    pad = 16
    pw, ph = w - 2 * pad, h - 2 * pad
    col = (165, 165, 165)
    cv2.rectangle(img, (pad, pad), (pad + pw, pad + ph), col, 1, cv2.LINE_AA)
    cv2.line(img, (pad + pw // 2, pad), (pad + pw // 2, pad + ph), col, 1, cv2.LINE_AA)
    cv2.circle(img, (pad + pw // 2, pad + ph // 2), int(round(9.15 / 68.0 * ph)), col, 1, cv2.LINE_AA)
    pb_w = int(round(16.5 / 105.0 * pw))
    pb_y1 = pad + int(round((68.0 - 40.32) / 2.0 / 68.0 * ph))
    pb_y2 = pad + int(round((68.0 + 40.32) / 2.0 / 68.0 * ph))
    cv2.rectangle(img, (pad, pb_y1), (pad + pb_w, pb_y2), col, 1, cv2.LINE_AA)
    cv2.rectangle(img, (pad + pw - pb_w, pb_y1), (pad + pw, pb_y2), col, 1, cv2.LINE_AA)
    return img


def _to_mini(xm: float, ym: float, w: int, h: int, pad: int = 16) -> tuple[int, int]:
    pw, ph = w - 2 * pad, h - 2 * pad
    px = pad + int(round(float(np.clip(xm / 105.0, 0.0, 1.0)) * pw))
    py = pad + int(round(float(np.clip(ym / 68.0, 0.0, 1.0)) * ph))
    return (px, py)


def export_events_debug_video(
    video_path: str,
    output_path: Path,
    ball_states: dict[int, BallFrameState],
    touches: list[TouchCandidate],
    state_by_frame: dict[int, PossessionState],
    events: list[MatchEvent],
    attack_dir: dict[int, int],
    cam_ctx: CameraContext,
    cfg: EventDetectionConfig,
    max_frames: Optional[int] = None,
    out_size: tuple[int, int] = (1280, 720),
) -> Optional[str]:
    """Genera un video de depuración con picos cinemáticos, estado FSM, toques, pases y cono de remate."""
    out_w, out_h = out_size
    src_w, src_h = cam_ctx.frame_size
    sx = out_w / float(max(src_w, 1))
    sy = out_h / float(max(src_h, 1))

    touch_by_frame: dict[int, TouchCandidate] = {t.frame: t for t in touches}
    mini_base = _draw_mini_pitch(360, 232)
    mw, mh = mini_base.shape[1], mini_base.shape[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sink = ThreadedVideoWriter(str(output_path), fps=max(1.0, float(cam_ctx.fps)), size=(out_w, out_h))

    try:
        with ThreadedOpenCVReader(video_path, max_frames=max_frames, stride=1) as reader:
            for fr, frame in reader:
                vis = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA) if (frame.shape[1] != out_w or frame.shape[0] != out_h) else frame.copy()
                bs = ball_states.get(fr)
                fsm_state = state_by_frame.get(fr, "DEAD")
                h_p2f = cam_ctx.h_p2f_by_frame.get(fr)

                mini = mini_base.copy()

                # Eventos activos en este frame (o recientes ±15 frames para visibilidad)
                active_events = [ev for ev in events if ev.start_frame <= fr <= ev.end_frame + 15]
                for ev in active_events:
                    if ev.origin_m is None or ev.target_m is None:
                        continue
                    col_ev = (
                        (0, 210, 0)
                        if ev.event_type == "PASS_COMPLETED"
                        else ((0, 140, 255) if ev.event_type == "SHOT" else (40, 40, 230))
                    )
                    # Flecha en mini-cancha 2D
                    p0_m = _to_mini(ev.origin_m[0], ev.origin_m[1], mw, mh)
                    p1_m = _to_mini(ev.target_m[0], ev.target_m[1], mw, mh)
                    cv2.arrowedLine(mini, p0_m, p1_m, col_ev, 2, cv2.LINE_AA, tipLength=0.14)

                    # Cono de remate hacia el arco rival en mini-cancha 2D
                    if ev.event_type == "SHOT":
                        gx = 105.0 if attack_dir.get(ev.team_id, 1) > 0 else 0.0
                        g_top = _to_mini(gx, cfg.goal_y_min_m - cfg.goal_margin_m, mw, mh)
                        g_bot = _to_mini(gx, cfg.goal_y_max_m + cfg.goal_margin_m, mw, mh)
                        ov = mini.copy()
                        cv2.fillPoly(ov, [np.array([p0_m, g_top, g_bot], dtype=np.int32)], (0, 180, 255))
                        cv2.addWeighted(ov, 0.28, mini, 0.72, 0.0, mini)

                    # Vector de evento sobre el video original si hay H válida
                    if h_p2f is not None:
                        pts_cm = np.array(
                            [[ev.origin_m[0] * 100.0, ev.origin_m[1] * 100.0], [ev.target_m[0] * 100.0, ev.target_m[1] * 100.0]],
                            dtype=np.float64,
                        )
                        uv, ok = project_h(pts_cm, h_p2f)
                        if np.all(ok):
                            u0 = (int(round(uv[0, 0] * sx)), int(round(uv[0, 1] * sy)))
                            u1 = (int(round(uv[1, 0] * sx)), int(round(uv[1, 1] * sy)))
                            cv2.arrowedLine(vis, u0, u1, col_ev, 3, cv2.LINE_AA, tipLength=0.12)

                # Dibujar toques recientes (±4 frames) sobre el video
                for df in range(-4, 5):
                    t_cand = touch_by_frame.get(fr + df)
                    if t_cand is None:
                        continue
                    t_col = (
                        (50, 240, 50)
                        if t_cand.kind == "PLAYER_TOUCH"
                        else ((0, 230, 255) if t_cand.kind == "GROUND_BOUNCE" else (40, 40, 255))
                    )
                    tx = int(round(t_cand.ball_px[0] * sx))
                    ty = int(round(t_cand.ball_px[1] * sy))
                    cv2.circle(vis, (tx, ty), 14, t_col, 2, cv2.LINE_AA)
                    cv2.putText(vis, t_cand.kind, (tx + 16, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t_col, 2, cv2.LINE_AA)

                # Posición actual del balón en mini-cancha
                if bs is not None and bs.pitch_xy_m is not None:
                    bm = _to_mini(bs.pitch_xy_m[0], bs.pitch_xy_m[1], mw, mh)
                    cv2.circle(mini, bm, 5, (0, 235, 255), -1, cv2.LINE_AA)
                    cv2.circle(mini, bm, 5, (30, 30, 30), 1, cv2.LINE_AA)

                # Insertar mini-cancha en esquina inferior derecha
                vis[out_h - mh - 12 : out_h - 12, out_w - mw - 12 : out_w - 12] = mini

                # Barra superior HUD con estado FSM + aceleración compensada + evento activo
                cv2.rectangle(vis, (0, 0), (out_w, 46), (18, 22, 26), -1)
                acc_val = bs.accel_comp_px_s2 if bs is not None else 0.0
                ang_val = bs.angle_change_deg if bs is not None else 0.0
                ev_txt = f" | EVENTO: {active_events[-1].event_type} (Eq{active_events[-1].team_id}, {active_events[-1].trajectory_height})" if active_events else ""
                hud = f"Frame: {fr} | FSM: {fsm_state} | Accel: {acc_val:.0f} px/s2 | dAng: {ang_val:.1f} deg{ev_txt}"
                cv2.putText(vis, hud, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 250), 2, cv2.LINE_AA)

                # Barra visual de pico cinemático
                bar_ratio = min(1.0, acc_val / max(cfg.accel_peak_thresh_px_s2 * 1.5, 1.0))
                bar_w = int(round(bar_ratio * 220))
                bar_col = (40, 230, 40) if acc_val < cfg.accel_peak_thresh_px_s2 else (40, 60, 255)
                cv2.rectangle(vis, (out_w - 236, 14), (out_w - 16, 32), (60, 65, 70), -1)
                cv2.rectangle(vis, (out_w - 236, 14), (out_w - 236 + bar_w, 32), bar_col, -1)

                sink.write_frame(vis)
    finally:
        sink.close()

    return str(output_path)
