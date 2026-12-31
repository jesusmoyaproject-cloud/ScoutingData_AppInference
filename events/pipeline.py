"""Orquestador y CLI standalone para el pipeline de detección de eventos (pases y remates)."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional
import numpy as np

from common.config_loader import load_config
from events.camera_context import CameraContext, infer_attack_directions_and_gk_teams, load_camera_context
from events.config import EventDetectionConfig
from events.event_classifier import classify_events
from events.feature_exporter import extract_ml_feature_windows, save_ml_feature_windows
from events.possession_fsm import run_possession_fsm
from events.schemas import MatchEvent, PlayerFrameState
from events.touch_detector import compute_compensated_ball_states, detect_touches
from events.visualizer import export_events_debug_video


def _build_player_states(
    players_by_f: dict[int, list[dict[str, Any]]],
    smooth_players_2d: dict[tuple[int, int], tuple[float, float]],
    team_by_track: dict[int, int],
    fps: float,
) -> tuple[dict[int, list[PlayerFrameState]], dict[int, int], dict[int, int]]:
    """Construye `PlayerFrameState` con cabeza, pies, velocidad 2D y mapeo de porteros a su equipo."""
    # Primera pasada sin gk_team_map para inferir dirección de ataque y equipo de porteros
    prelim: dict[int, list[PlayerFrameState]] = {}
    for fr, p_list in players_by_f.items():
        items: list[PlayerFrameState] = []
        for p in p_list:
            tid = int(p["track_id"])
            cid = int(p["class_id"])
            x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
            bh = max(1.0, y2 - y1)
            cx = float(p["cx"])
            is_gk = cid == 1
            t_id = 3 if cid == 3 else (2 if is_gk else int(team_by_track.get(tid, 0)))
            pitch_xy = smooth_players_2d.get((fr, tid))
            items.append(
                PlayerFrameState(
                    track_id=tid,
                    class_id=cid,
                    team_id=t_id,
                    is_goalkeeper=is_gk,
                    bbox_xyxy=(x1, y1, x2, y2),
                    foot_px=(cx, y2),
                    head_px=(cx, y1 + 0.12 * bh),
                    pitch_xy_m=pitch_xy,
                    vel_2d_mps=None,
                    confidence=float(p["confidence"]),
                    source=str(p["source"]),
                )
            )
        prelim[fr] = items

    attack_dir, gk_team_map = infer_attack_directions_and_gk_teams(prelim)

    # Calcular velocidades 2D por track_id y aplicar gk_team_map
    eff_fps = max(float(fps), 15.0)
    prev_pos: dict[int, tuple[int, tuple[float, float]]] = {}
    final_by_f: dict[int, list[PlayerFrameState]] = {}
    for fr in sorted(prelim.keys()):
        out_list: list[PlayerFrameState] = []
        for p in prelim[fr]:
            vel_2d: Optional[tuple[float, float]] = None
            if p.pitch_xy_m is not None and p.track_id >= 0:
                if p.track_id in prev_pos:
                    p_fr, p_xy = prev_pos[p.track_id]
                    dt = max(1, fr - p_fr) / eff_fps
                    if dt <= 0.5:
                        vel_2d = ((p.pitch_xy_m[0] - p_xy[0]) / dt, (p.pitch_xy_m[1] - p_xy[1]) / dt)
                prev_pos[p.track_id] = (fr, p.pitch_xy_m)
            mapped_team = gk_team_map.get(p.track_id, p.team_id) if p.is_goalkeeper else p.team_id
            out_list.append(
                PlayerFrameState(
                    track_id=p.track_id,
                    class_id=p.class_id,
                    team_id=mapped_team,
                    is_goalkeeper=p.is_goalkeeper,
                    bbox_xyxy=p.bbox_xyxy,
                    foot_px=p.foot_px,
                    head_px=p.head_px,
                    pitch_xy_m=p.pitch_xy_m,
                    vel_2d_mps=vel_2d,
                    confidence=p.confidence,
                    source=p.source,
                )
            )
        final_by_f[fr] = out_list

    return final_by_f, attack_dir, gk_team_map


def _save_events_csv(events: list[MatchEvent], csv_path: Path) -> None:
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "event_id", "event_type", "segment_id", "start_frame", "end_frame", "timestamp_s",
            "team_id", "actor_track_id", "receiver_track_id", "receiver_team_id",
            "origin_x_m", "origin_y_m", "target_x_m", "target_y_m", "distance_m",
            "launch_speed_mps", "trajectory_height", "shot_target_y_m", "shot_on_target_est",
            "confidence", "h_quality", "notes",
        ])
        for ev in events:
            w.writerow([
                ev.event_id, ev.event_type, ev.segment_id, ev.start_frame, ev.end_frame, ev.timestamp_s,
                ev.team_id, ev.actor_track_id, ev.receiver_track_id, ev.receiver_team_id,
                ev.origin_m[0] if ev.origin_m else "", ev.origin_m[1] if ev.origin_m else "",
                ev.target_m[0] if ev.target_m else "", ev.target_m[1] if ev.target_m else "",
                ev.distance_m if ev.distance_m is not None else "",
                ev.launch_speed_mps if ev.launch_speed_mps is not None else "",
                ev.trajectory_height,
                ev.shot_target_y_m if ev.shot_target_y_m is not None else "",
                ev.shot_on_target_est if ev.shot_on_target_est is not None else "",
                ev.confidence, ev.h_quality, ev.notes,
            ])


def run_event_detection_from_memory(
    ball_raw_by_frame: dict[int, dict[str, Any]],
    ball_2d_by_frame: dict[int, dict[str, Any]],
    players_by_frame_raw: dict[int, list[dict[str, Any]]],
    smooth_players_2d: dict[tuple[int, int], tuple[float, float]],
    team_by_track: dict[int, int],
    cam_ctx: CameraContext,
    events_out_dir: Path,
    cfg: EventDetectionConfig,
    video_path: Optional[str] = None,
    videos_out_dir: Optional[Path] = None,
    profile_name: str = "run",
    max_frames: Optional[int] = None,
    write_debug_video: Optional[bool] = None,
    return_runtime_objects: bool = False,
) -> dict[str, Any]:
    """Ejecuta los 4 módulos de detección de eventos sobre los datos en memoria del pipeline combinado."""
    events_out_dir.mkdir(parents=True, exist_ok=True)

    players_by_f, attack_dir, gk_team_map = _build_player_states(
        players_by_frame_raw, smooth_players_2d, team_by_track, cam_ctx.fps
    )

    # Módulo 1: Cinemática compensada + Toques
    ball_states = compute_compensated_ball_states(ball_raw_by_frame, ball_2d_by_frame, cam_ctx, cfg)
    touches = detect_touches(ball_states, players_by_f, cam_ctx.fps, cfg)

    # Módulo 2: FSM de posesión
    state_by_frame, intervals, flights = run_possession_fsm(ball_states, players_by_f, touches, cam_ctx.fps, cfg)

    # Módulo 3: Clasificador de Pases y Remates
    events = classify_events(flights, ball_states, players_by_f, attack_dir, cam_ctx.fps, cfg)

    # Persistencia de resultados
    events_json_path = events_out_dir / "events.json"
    events_csv_path = events_out_dir / "events.csv"
    touches_json_path = events_out_dir / "touches.json"
    intervals_json_path = events_out_dir / "possession_intervals.json"

    events_json_path.write_text(json.dumps([e.to_dict() for e in events], indent=2, ensure_ascii=False), encoding="utf-8")
    _save_events_csv(events, events_csv_path)
    touches_json_path.write_text(json.dumps([t.to_dict() for t in touches], indent=2, ensure_ascii=False), encoding="utf-8")
    intervals_json_path.write_text(json.dumps([iv.to_dict() for iv in intervals], indent=2, ensure_ascii=False), encoding="utf-8")

    # Módulo 4: Ventanas ML (±R frames)
    ml_paths: dict[str, Optional[str]] = {"jsonl": None, "parquet": None}
    n_ml_windows = 0
    if cfg.export_ml_windows:
        windows = extract_ml_feature_windows(touches, events, ball_states, players_by_f, attack_dir, cam_ctx.fps, cfg)
        n_ml_windows = len(windows)
        ml_paths = save_ml_feature_windows(windows, events_out_dir, export_parquet=cfg.export_parquet_if_available)

    # Video de depuración visual (solo si está habilitado y no se integrará en combined_2d)
    do_debug_vid = cfg.export_debug_video if write_debug_video is None else bool(write_debug_video)
    debug_video_path: Optional[str] = None
    if do_debug_vid and video_path and Path(video_path).exists():
        v_dir = videos_out_dir or events_out_dir
        debug_video_path = export_events_debug_video(
            video_path=video_path,
            output_path=v_dir / f"events_debug_{profile_name}.mp4",
            ball_states=ball_states,
            touches=touches,
            state_by_frame=state_by_frame,
            events=events,
            attack_dir=attack_dir,
            cam_ctx=cam_ctx,
            cfg=cfg,
            max_frames=max_frames,
        )

    counts: dict[str, int] = {}
    for ev in events:
        counts[ev.event_type] = counts.get(ev.event_type, 0) + 1

    result: dict[str, Any] = {
        "attack_direction": {f"TEAM_{k}": ("RIGHT_X105" if v > 0 else "LEFT_X0") for k, v in attack_dir.items()},
        "gk_team_map": {str(k): v for k, v in gk_team_map.items()},
        "total_touches": len(touches),
        "total_flights": len(flights),
        "total_events": len(events),
        "event_counts": counts,
        "ml_windows_count": n_ml_windows,
        "events_json": str(events_json_path),
        "events_csv": str(events_csv_path),
        "touches_json": str(touches_json_path),
        "possession_intervals_json": str(intervals_json_path),
        "ml_windows_jsonl": ml_paths["jsonl"],
        "ml_windows_parquet": ml_paths["parquet"],
        "events_debug_video": debug_video_path,
    }
    if return_runtime_objects:
        result["_runtime"] = {
            "events": events,
            "touches": touches,
            "state_by_frame": state_by_frame,
            "attack_dir": attack_dir,
        }
    return result


def run_event_detection_standalone(
    base_output_dir: Path,
    cfg_dict: dict[str, Any],
    video_path: Optional[str] = None,
) -> dict[str, Any]:
    """Ejecuta detección de eventos offline leyendo los artefactos ya generados (sin re-correr YOLO)."""
    ev_cfg = EventDetectionConfig.from_dict(cfg_dict)
    homo_dir = base_output_dir / "homography"
    ball_dir = base_output_dir / "ball"
    player_dir = base_output_dir / "player"
    all_dir = base_output_dir / "all"
    events_dir = base_output_dir / "events"

    cam_ctx = load_camera_context(homo_dir)
    if cam_ctx is None:
        raise FileNotFoundError(
            f"No se encontró `homography_sequence.npz` en {homo_dir}. Ejecuta primero `--task all`."
        )

    # Cargar balón limpio y 2D proyectado
    ball_raw: dict[int, dict[str, Any]] = {}
    ball_clean_csv = ball_dir / "detections_clean.csv"
    if ball_clean_csv.exists():
        with open(ball_clean_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fr = int(row["frame"])
                ball_raw[fr] = {
                    "source": row["source"],
                    "confidence": float(row["confidence"]),
                    "cx": float(row["cx"]),
                    "cy": float(row["cy"]),
                    "width": float(row["width"]),
                    "height": float(row["height"]),
                }

    players_raw: dict[int, list[dict[str, Any]]] = {}
    player_clean_csv = player_dir / "detections_player_clean.csv"
    if player_clean_csv.exists():
        with open(player_clean_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fr = int(row["frame"])
                players_raw.setdefault(fr, []).append({
                    "track_id": int(row["track_id"]),
                    "class_id": int(row["class_id"]),
                    "source": row["source"],
                    "confidence": float(row["confidence"]),
                    "x1": float(row["x1"]),
                    "y1": float(row["y1"]),
                    "x2": float(row["x2"]),
                    "y2": float(row["y2"]),
                    "cx": float(row["cx"]),
                    "cy": float(row["cy"]),
                })

    smooth_players_2d: dict[tuple[int, int], tuple[float, float]] = {}
    team_by_track: dict[int, int] = {}
    ball_2d: dict[int, dict[str, Any]] = {}
    proj_csv = all_dir / "projections_2d.csv"
    if not proj_csv.exists():
        proj_csv = base_output_dir / "projections_2d.csv"
    if proj_csv.exists():
        with open(proj_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fr = int(row["frame"])
                if row["entity_type"] == "player":
                    tid = int(row["track_id"])
                    smooth_players_2d[(fr, tid)] = (float(row["pitch_x_m"]), float(row["pitch_y_m"]))
                    if "team_id" in row and row["team_id"] != "":
                        team_by_track[tid] = int(row["team_id"])
                elif row["entity_type"] == "ball":
                    base = dict(ball_raw.get(fr, {"cx": float(row["det_x_px"]), "cy": float(row["det_y_px"]), "confidence": float(row["confidence"])}))
                    base["source"] = row["source"]
                    base["pitch_m"] = (float(row["pitch_x_m"]), float(row["pitch_y_m"]))
                    ball_2d[fr] = base

    return run_event_detection_from_memory(
        ball_raw_by_frame=ball_raw,
        ball_2d_by_frame=ball_2d,
        players_by_frame_raw=players_raw,
        smooth_players_2d=smooth_players_2d,
        team_by_track=team_by_track,
        cam_ctx=cam_ctx,
        events_out_dir=events_dir,
        cfg=ev_cfg,
        video_path=video_path or cfg_dict.get("video"),
        videos_out_dir=Path(cfg_dict.get("videos_output_dir", events_dir)),
        profile_name=str(cfg_dict.get("name", "standalone")),
        max_frames=cfg_dict.get("inference", {}).get("max_frames"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Detección offline de eventos (pases y remates)")
    parser.add_argument("--config", required=True, help="Ruta al archivo YAML de configuración")
    parser.add_argument("--output-dir", default=None, help="Directorio base de salidas (ej. outputs/engine)")
    parser.add_argument("--video", default=None, help="Ruta opcional al video para render de depuración")
    args = parser.parse_args()

    cfg = load_config(config_path=args.config, task="events", video_override=args.video, output_dir_override=args.output_dir)
    base_out = Path(cfg["base_output_dir"])
    metrics = run_event_detection_standalone(base_out, cfg, video_path=args.video)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
