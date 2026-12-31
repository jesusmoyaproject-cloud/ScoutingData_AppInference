"""Exportador de `tracking_output.json` y `match_metadata.json` según el contrato del Frontend 2D."""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Optional
import numpy as np

from combined.aerial_physics import project_px_to_m
from homography.geometry import ViewTransformer
from homography.pitch_config import CONFIG, SoccerPitchConfiguration

_CM_TO_M_SCALE = np.diag([0.01, 0.01, 1.0]).astype(np.float64)

_EVENT_TYPE_TO_CATEGORY: dict[str, str] = {
    "PASS_COMPLETED": "PASE",
    "PASS_FAILED": "PASE",
    "INTERCEPTION": "OF_RECU",
    "SHOT": "OCASION",
}


def build_pitch_dimensions_m(pitch_cfg: SoccerPitchConfiguration = CONFIG) -> dict[str, float]:
    """Dimensiones canónicas de cancha en metros esperadas por `extractPitchDimensions` en Frontend."""
    return {
        "length": round(pitch_cfg.length / 100.0, 2),
        "width": round(pitch_cfg.width / 100.0, 2),
        "penalty_box_length": round(pitch_cfg.penalty_box_length / 100.0, 2),
        "penalty_box_width": round(pitch_cfg.penalty_box_width / 100.0, 2),
        "goal_box_length": round(pitch_cfg.goal_box_length / 100.0, 2),
        "goal_box_width": round(pitch_cfg.goal_box_width / 100.0, 2),
        "centre_circle_radius": round(pitch_cfg.centre_circle_radius / 100.0, 2),
        "penalty_spot_distance": round(pitch_cfg.penalty_spot_distance / 100.0, 2),
    }


def build_teams_metadata(team_log: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Convierte el log del `TeamColorClassifier` al formato `metadata.teams` ('0' y '1')."""
    raw_teams = team_log.get("teams", {}) if isinstance(team_log, dict) else {}
    team_a = raw_teams.get("TEAM_A", {})
    team_b = raw_teams.get("TEAM_B", {})
    return {
        "0": {
            "team_id": 0,
            "label": "TEAM_A",
            "primary_color_hex": team_a.get("display_hex", "#1d4ed8"),
            "raw_color_hex": team_a.get("raw_hex", team_a.get("display_hex", "#1d4ed8")),
            "display_bgr": team_a.get("display_bgr", [216, 78, 29]),
            "track_count": int(team_a.get("track_count", 0)),
            "real_team_id": None,
            "real_team_name": None,
        },
        "1": {
            "team_id": 1,
            "label": "TEAM_B",
            "primary_color_hex": team_b.get("display_hex", "#d97706"),
            "raw_color_hex": team_b.get("raw_hex", team_b.get("display_hex", "#d97706")),
            "display_bgr": team_b.get("display_bgr", [6, 119, 217]),
            "track_count": int(team_b.get("track_count", 0)),
            "real_team_id": None,
            "real_team_name": None,
        },
    }


def h_cm_to_m_matrix(vt_f2p: Optional[ViewTransformer]) -> Optional[list[list[float]]]:
    """
    Convierte la homografía `frame_px -> pitch_cm` en `frame_px -> pitch_m` (0..105m, 0..68m)
    lista para `projectPixelToPitch(px, py, H)` del Frontend.
    """
    if vt_f2p is None:
        return None
    h_m = _CM_TO_M_SCALE @ np.asarray(vt_f2p.m, dtype=np.float64)
    if not np.all(np.isfinite(h_m)):
        return None
    if abs(float(h_m[2, 2])) > 1e-12:
        h_m = h_m / h_m[2, 2]
    return [[round(float(v), 8) for v in row] for row in h_m]


def _format_events_for_frontend(events_list: list[Any], fps: float) -> list[dict[str, Any]]:
    eff_fps = max(float(fps), 1.0)
    formatted: list[dict[str, Any]] = []
    for ev in events_list:
        ev_type = str(getattr(ev, "event_type", "EVENT"))
        start_f = int(getattr(ev, "start_frame", 0))
        end_f = int(getattr(ev, "end_frame", start_f))
        ts = getattr(ev, "timestamp_s", None)
        if ts is None:
            ts = start_f / eff_fps
        origin_m = getattr(ev, "origin_m", None)
        target_m = getattr(ev, "target_m", None)
        formatted.append({
            "event_id": int(getattr(ev, "event_id", len(formatted) + 1)),
            "category": _EVENT_TYPE_TO_CATEGORY.get(ev_type, "BALON"),
            "event_type": ev_type,
            "timestamp": round(float(ts), 3),
            "start_frame": start_f,
            "end_frame": end_f,
            "team_id": int(getattr(ev, "team_id", 0)),
            "actor_track_id": getattr(ev, "actor_track_id", None),
            "receiver_track_id": getattr(ev, "receiver_track_id", None),
            "origin_m": [round(float(origin_m[0]), 2), round(float(origin_m[1]), 2)] if origin_m else None,
            "target_m": [round(float(target_m[0]), 2), round(float(target_m[1]), 2)] if target_m else None,
            "distance_m": round(float(ev.distance_m), 2) if getattr(ev, "distance_m", None) is not None else None,
            "launch_speed_mps": round(float(ev.launch_speed_mps), 2) if getattr(ev, "launch_speed_mps", None) is not None else None,
            "trajectory_height": getattr(ev, "trajectory_height", None),
            "confidence": round(float(getattr(ev, "confidence", 0.0)), 3),
        })
    return formatted


def export_tracking_and_metadata_json(
    out_dir: Path,
    video_path: str,
    fps: float,
    frame_size: tuple[int, int],
    processed_frames: int,
    frame_stride: int,
    players_by_f: dict[int, list[dict[str, Any]]],
    smooth_players_2d: dict[tuple[int, int], tuple[float, float]],
    ball_2d_by_f: dict[int, dict[str, Any]],
    h_p2f_by_frame: dict[int, Optional[np.ndarray]],
    f2p_by_frame: dict[int, Optional[ViewTransformer]],
    team_by_track: dict[int, int],
    team_log: dict[str, Any],
    events_list: list[Any],
    events_metrics: Optional[dict[str, Any]],
    inference_summary: dict[str, Any],
    pitch_cfg: SoccerPitchConfiguration = CONFIG,
) -> tuple[Path, Path]:
    """
    Genera `tracking_output.json` y `match_metadata.json` cumpliendo estrictamente el contrato
    de lectura de `scoutingData_FrontEnd` (`analysis.py` + `analysis.js`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_fps = max(float(fps), 1.0)
    fw, fh = int(frame_size[0]), int(frame_size[1])
    video_name = Path(video_path).name

    pitch_dims_m = build_pitch_dimensions_m(pitch_cfg)
    teams_meta = build_teams_metadata(team_log)
    team_hex = {
        0: teams_meta["0"]["primary_color_hex"],
        1: teams_meta["1"]["primary_color_hex"],
    }

    gk_team_map: dict[int, int] = {}
    if isinstance(events_metrics, dict) and isinstance(events_metrics.get("gk_team_map"), dict):
        for k, v in events_metrics["gk_team_map"].items():
            try:
                gk_team_map[int(k)] = int(v)
            except (TypeError, ValueError):
                pass

    all_frame_ids = sorted(set(h_p2f_by_frame.keys()) | set(players_by_f.keys()) | set(ball_2d_by_f.keys()))
    total_frames = len(all_frame_ids)
    duration_s = round((all_frame_ids[-1] + 1) / eff_fps, 3) if all_frame_ids else 0.0

    unique_tracks: set[int] = set()
    frames_out: list[dict[str, Any]] = []
    frames_with_valid_h = 0

    for frame_idx in all_frame_ids:
        vt_f2p = f2p_by_frame.get(frame_idx)
        h_mat_m = h_cm_to_m_matrix(vt_f2p)
        h_valid = h_mat_m is not None
        if h_valid:
            frames_with_valid_h += 1

        players_out: list[dict[str, Any]] = []
        for p in players_by_f.get(frame_idx, []):
            tid = int(p["track_id"])
            cid = int(p["class_id"])
            if tid >= 0:
                unique_tracks.add(tid)

            px_m: Optional[float] = None
            py_m: Optional[float] = None
            if vt_f2p is not None:
                if tid >= 0:
                    sm_pt = smooth_players_2d.get((frame_idx, tid))
                    if sm_pt is not None:
                        px_m, py_m = float(sm_pt[0]), float(sm_pt[1])
                else:
                    raw_m = project_px_to_m(vt_f2p, float(p["cx"]), float(p["foot_y"]))
                    if raw_m is not None:
                        px_m, py_m = float(raw_m[0]), float(raw_m[1])

            if px_m is not None and not np.isfinite(px_m):
                px_m = None
            if py_m is not None and not np.isfinite(py_m):
                py_m = None

            if cid == 3:
                role = "referee"
                t_id = -1
                t_col = "#1f2937"
            elif cid == 1:
                role = "goalkeeper"
                t_id = gk_team_map.get(tid, 2)
                t_col = team_hex.get(t_id, "#d97706")
            else:
                role = "player"
                t_id = int(team_by_track.get(tid, 0))
                t_col = team_hex.get(t_id, "#1d4ed8")

            players_out.append({
                "track_id": tid,
                "class_id": cid,
                "role": role,
                "team_id": t_id,
                "team_color": t_col,
                "confidence": round(float(p["confidence"]), 4),
                "source": str(p.get("source", "observed")),
                "bbox": [
                    round(float(p["x1"]), 2),
                    round(float(p["y1"]), 2),
                    round(float(p["x2"]), 2),
                    round(float(p["y2"]), 2),
                ],
                "pixel_x": round(float(p["cx"]), 2),
                "pixel_y": round(float(p["foot_y"]), 2),
                "pitch_x": round(px_m, 3) if px_m is not None else None,
                "pitch_y": round(py_m, 3) if py_m is not None else None,
            })

        ball_out: Optional[dict[str, Any]] = None
        b_2d = ball_2d_by_f.get(frame_idx)
        if b_2d is not None:
            b_pitch = b_2d.get("pitch_m")
            if b_pitch is None and vt_f2p is not None:
                pm = project_px_to_m(vt_f2p, float(b_2d["cx"]), float(b_2d["cy"]))
                if pm is not None:
                    b_pitch = (float(pm[0]), float(pm[1]))
            bx_m = round(float(b_pitch[0]), 3) if (b_pitch is not None and np.isfinite(b_pitch[0])) else None
            by_m = round(float(b_pitch[1]), 3) if (b_pitch is not None and np.isfinite(b_pitch[1])) else None
            ball_out = {
                "confidence": round(float(b_2d.get("confidence", 0.0)), 4),
                "source": str(b_2d.get("source", "observed")),
                "bbox": [
                    round(float(b_2d.get("x1", b_2d["cx"])), 2),
                    round(float(b_2d.get("y1", b_2d["cy"])), 2),
                    round(float(b_2d.get("x2", b_2d["cx"])), 2),
                    round(float(b_2d.get("y2", b_2d["cy"])), 2),
                ],
                "pixel_x": round(float(b_2d["cx"]), 2),
                "pixel_y": round(float(b_2d["cy"]), 2),
                "pitch_x": bx_m,
                "pitch_y": by_m,
                "z_norm": round(float(b_2d.get("z_norm", 0.0)), 3),
            }

        frames_out.append({
            "frame": int(frame_idx),
            "frame_index": int(frame_idx),
            "timestamp": round(frame_idx / eff_fps, 4),
            "homography": {
                "valid": h_valid,
                "matrix": h_mat_m,
            },
            "players": players_out,
            "ball": ball_out,
        })

    match_info = {
        "video_name": video_name,
        "fps": round(eff_fps, 3),
        "width": fw,
        "height": fh,
        "total_frames": total_frames,
        "processed_frames": int(processed_frames),
        "frame_stride": int(frame_stride),
        "duration_seconds": duration_s,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    possession_stats = {
        "total_touches": int(events_metrics.get("total_touches", 0)) if isinstance(events_metrics, dict) else 0,
        "total_flights": int(events_metrics.get("total_flights", 0)) if isinstance(events_metrics, dict) else 0,
        "total_events": int(events_metrics.get("total_events", 0)) if isinstance(events_metrics, dict) else 0,
        "event_counts": events_metrics.get("event_counts", {}) if isinstance(events_metrics, dict) else {},
        "attack_direction": events_metrics.get("attack_direction", {}) if isinstance(events_metrics, dict) else {},
    }

    inference_meta = dict(inference_summary)
    inference_meta["frames_with_valid_homography"] = frames_with_valid_h
    inference_meta["homography_rate"] = round(frames_with_valid_h / total_frames, 4) if total_frames else 0.0
    inference_meta["unique_tracks"] = len(unique_tracks)
    inference_meta["clustering_mode"] = team_log.get("clustering_mode") if isinstance(team_log, dict) else None
    inference_meta["chroma_spread"] = team_log.get("chroma_spread") if isinstance(team_log, dict) else None

    match_metadata = {
        "schema_version": "1.0",
        "match_info": match_info,
        "pitch": {
            "dimensions_m": pitch_dims_m,
        },
        "teams": teams_meta,
        "possession_stats": possession_stats,
        "inference": inference_meta,
    }

    tracking_payload = {
        "metadata": {
            **match_info,
            "pitch": {"dimensions_m": pitch_dims_m},
            "teams": teams_meta,
            "possession_stats": possession_stats,
            "inference": inference_meta,
        },
        "frames": frames_out,
        "events": _format_events_for_frontend(events_list, eff_fps),
    }

    tracking_path = out_dir / "tracking_output.json"
    metadata_path = out_dir / "match_metadata.json"

    with open(tracking_path, mode="w", encoding="utf-8") as f:
        json.dump(tracking_payload, f, ensure_ascii=False, separators=(",", ":"))
    with open(metadata_path, mode="w", encoding="utf-8") as f:
        json.dump(match_metadata, f, indent=2, ensure_ascii=False)

    return tracking_path, metadata_path
