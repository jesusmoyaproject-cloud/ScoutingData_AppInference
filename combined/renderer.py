"""Renderizado de cancha táctica 2D y anotación del panel de video broadcast."""

from typing import Any, Optional
import cv2
import numpy as np
import supervision as sv

from combined.aerial_physics import draw_aerial_drop_lines
from homography.geometry import project_h
from homography.pitch_config import SoccerPitchConfiguration


def draw_pitch_lines_2d(
    img: np.ndarray,
    margin_x: int,
    margin_top: int,
    pitch_w: int,
    pitch_h: int,
    pitch_cfg: SoccerPitchConfiguration,
    line_col: tuple[int, int, int] = (165, 165, 165),
    thickness: int = 1,
) -> None:
    """Dibuja únicamente las líneas FIFA sobre un lienzo 2D existente."""
    length_m = pitch_cfg.length / 100.0
    width_m = pitch_cfg.width / 100.0
    sx = pitch_w / length_m
    sy = pitch_h / width_m

    def to_px(xm: float, ym: float) -> tuple[int, int]:
        return (int(round(margin_x + xm * sx)), int(round(margin_top + ym * sy)))

    cv2.rectangle(img, to_px(0.0, 0.0), to_px(length_m, width_m), line_col, thickness, cv2.LINE_AA)
    cv2.line(img, to_px(length_m / 2.0, 0.0), to_px(length_m / 2.0, width_m), line_col, thickness, cv2.LINE_AA)

    center_px = to_px(length_m / 2.0, width_m / 2.0)
    r_px_x = int(round((pitch_cfg.centre_circle_radius / 100.0) * sx))
    r_px_y = int(round((pitch_cfg.centre_circle_radius / 100.0) * sy))
    cv2.ellipse(img, center_px, (r_px_x, r_px_y), 0, 0, 360, line_col, thickness, cv2.LINE_AA)
    cv2.circle(img, center_px, 2, line_col, -1, cv2.LINE_AA)

    pb_l = pitch_cfg.penalty_box_length / 100.0
    pb_w = pitch_cfg.penalty_box_width / 100.0
    gb_l = pitch_cfg.goal_box_length / 100.0
    gb_w = pitch_cfg.goal_box_width / 100.0
    ps_d = pitch_cfg.penalty_spot_distance / 100.0
    r_m = pitch_cfg.centre_circle_radius / 100.0

    cv2.rectangle(img, to_px(0.0, (width_m - pb_w) / 2.0), to_px(pb_l, (width_m + pb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.rectangle(img, to_px(length_m - pb_l, (width_m - pb_w) / 2.0), to_px(length_m, (width_m + pb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.rectangle(img, to_px(0.0, (width_m - gb_w) / 2.0), to_px(gb_l, (width_m + gb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.rectangle(img, to_px(length_m - gb_l, (width_m - gb_w) / 2.0), to_px(length_m, (width_m + gb_w) / 2.0), line_col, thickness, cv2.LINE_AA)
    cv2.circle(img, to_px(ps_d, width_m / 2.0), 2, line_col, -1, cv2.LINE_AA)
    cv2.circle(img, to_px(length_m - ps_d, width_m / 2.0), 2, line_col, -1, cv2.LINE_AA)

    d_diff = pb_l - ps_d
    if 0.0 < d_diff < r_m:
        ang_deg = float(np.degrees(np.arccos(d_diff / r_m)))
        cv2.ellipse(img, to_px(ps_d, width_m / 2.0), (r_px_x, r_px_y), 0, -ang_deg, ang_deg, line_col, thickness, cv2.LINE_AA)
        cv2.ellipse(
            img,
            to_px(length_m - ps_d, width_m / 2.0),
            (r_px_x, r_px_y),
            0,
            180.0 - ang_deg,
            180.0 + ang_deg,
            line_col,
            thickness,
            cv2.LINE_AA,
        )


def draw_pitch_2d(
    canvas_w: int,
    canvas_h: int,
    margin_x: int,
    margin_top: int,
    margin_bot: int,
    pitch_cfg: SoccerPitchConfiguration,
) -> np.ndarray:
    """Dibuja una cancha 2D estilo táctico limpio (fondo blanco, líneas grises FIFA 105m x 68m)."""
    img = np.full((canvas_h, canvas_w, 3), (255, 255, 255), dtype=np.uint8)
    pw = canvas_w - 2 * margin_x
    ph = canvas_h - margin_top - margin_bot

    cv2.rectangle(img, (margin_x, margin_top), (margin_x + pw, margin_top + ph), (251, 252, 250), -1)
    draw_pitch_lines_2d(img, margin_x, margin_top, pw, ph, pitch_cfg, line_col=(165, 165, 165), thickness=1)

    cv2.rectangle(img, (0, 0), (canvas_w, margin_top - 10), (246, 247, 249), -1)
    cv2.line(img, (0, margin_top - 10), (canvas_w, margin_top - 10), (220, 222, 226), 1)
    return img


def annotate_left_panel_sv(
    frame: np.ndarray,
    frame_idx: int,
    players: list[dict[str, Any]],
    ball: dict[str, Any] | None,
    box_annotator: sv.BoxAnnotator,
    label_annotator: sv.LabelAnnotator,
    h_p2f: np.ndarray | None,
    wireframe_lines: list[np.ndarray],
    vid_w: int,
    vid_h: int,
    aerial_trail_px: Optional[list[tuple[tuple[float, float], tuple[float, float]]]] = None,
    active_events: Optional[list[Any]] = None,
    recent_touches: Optional[list[Any]] = None,
    fsm_state: Optional[str] = None,
) -> np.ndarray:
    """Anota el frame original usando supervision (BoxAnnotator + LabelAnnotator) + wireframe de cancha."""
    annotated = frame.copy()
    h_src, w_src = frame.shape[:2]

    if h_p2f is not None:
        bound = 2 * max(w_src, h_src)
        for line in wireframe_lines:
            xy, valid = project_h(line, h_p2f)
            valid &= (np.abs(xy[:, 0]) < bound) & (np.abs(xy[:, 1]) < bound)
            idx = np.flatnonzero(valid)
            if idx.size < 2:
                continue
            for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                if len(seg) >= 2:
                    cv2.polylines(
                        annotated,
                        [np.round(xy[seg]).astype(np.int32)],
                        False,
                        (255, 220, 80),
                        1,
                        cv2.LINE_AA,
                    )

    xyxy_list: list[list[float]] = []
    class_ids: list[int] = []
    tracker_ids: list[int] = []
    labels: list[str] = []

    for p in players:
        xyxy_list.append([p["x1"], p["y1"], p["x2"], p["y2"]])
        class_ids.append(p["class_id"])
        tracker_ids.append(p["track_id"])
        role = {1: "GK", 2: "P", 3: "REF"}.get(p["class_id"], "P")
        labels.append(f"{role}#{p['track_id']}" if p["track_id"] >= 0 else role)

    if ball is not None:
        xyxy_list.append([ball["x1"], ball["y1"], ball["x2"], ball["y2"]])
        class_ids.append(0)
        tracker_ids.append(0)
        labels.append("BALL")

    if xyxy_list:
        dets = sv.Detections(
            xyxy=np.array(xyxy_list, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int),
            tracker_id=np.array(tracker_ids, dtype=int),
        )
        annotated = box_annotator.annotate(scene=annotated, detections=dets)
        annotated = label_annotator.annotate(scene=annotated, detections=dets, labels=labels)

    if aerial_trail_px:
        draw_aerial_drop_lines(annotated, aerial_trail_px)

    if active_events and h_p2f is not None:
        for ev in active_events:
            if ev.origin_m is None or ev.target_m is None:
                continue
            col_ev = (
                (0, 210, 0)
                if ev.event_type == "PASS_COMPLETED"
                else ((0, 140, 255) if ev.event_type == "SHOT" else (40, 40, 235))
            )
            pts_cm = np.array(
                [[ev.origin_m[0] * 100.0, ev.origin_m[1] * 100.0], [ev.target_m[0] * 100.0, ev.target_m[1] * 100.0]],
                dtype=np.float64,
            )
            uv, ok = project_h(pts_cm, h_p2f)
            if np.all(ok):
                u0 = (int(round(uv[0, 0])), int(round(uv[0, 1])))
                u1 = (int(round(uv[1, 0])), int(round(uv[1, 1])))
                cv2.arrowedLine(annotated, u0, u1, col_ev, 3, cv2.LINE_AA, tipLength=0.12)

    if recent_touches:
        for t_cand in recent_touches:
            t_col = (
                (50, 240, 50)
                if t_cand.kind == "PLAYER_TOUCH"
                else ((0, 230, 255) if t_cand.kind == "GROUND_BOUNCE" else (40, 40, 255))
            )
            tx, ty = int(round(t_cand.ball_px[0])), int(round(t_cand.ball_px[1]))
            cv2.circle(annotated, (tx, ty), 15, t_col, 2, cv2.LINE_AA)

    resized = cv2.resize(annotated, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
    h_tag = "H: OK" if h_p2f is not None else "H: N/A"
    ev_hud = ""
    if active_events:
        ev_last = active_events[-1]
        eq_lbl = "Eq A" if ev_last.team_id == 0 else "Eq B"
        ev_hud = f" | {ev_last.event_type} ({eq_lbl}, {ev_last.trajectory_height})"
    fsm_hud = f" | {fsm_state}" if fsm_state else ""
    hud_str = f"Frame: {frame_idx} | {h_tag}{fsm_hud}{ev_hud}"
    (tw_h, _), _ = cv2.getTextSize(hud_str, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    cv2.rectangle(resized, (10, 10), (min(vid_w - 10, 28 + tw_h), 40), (16, 20, 24), -1)
    cv2.putText(
        resized,
        hud_str,
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return resized
