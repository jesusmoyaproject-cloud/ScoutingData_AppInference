"""Módulo 4: Exportador de ventanas temporales (±R frames) listas para entrenamiento ML futuro."""

import json
from pathlib import Path
from typing import Optional
import numpy as np

from events.config import EventDetectionConfig
from events.schemas import (
    BallFrameState,
    MLFeatureWindow,
    MatchEvent,
    PlayerFrameState,
    TouchCandidate,
)


def extract_ml_feature_windows(
    touches: list[TouchCandidate],
    events: list[MatchEvent],
    ball_states: dict[int, BallFrameState],
    players_by_frame: dict[int, list[PlayerFrameState]],
    attack_dir: dict[int, int],
    fps: float,
    cfg: EventDetectionConfig,
) -> list[MLFeatureWindow]:
    """Extrae una `MLFeatureWindow` simétrica de ±R frames alrededor de cada `TouchCandidate`."""
    radius = max(1, int(cfg.ml_window_radius_frames))
    label_by_touch: dict[int, str] = {}
    for ev in events:
        label_by_touch[ev.origin_touch_id] = ev.event_type

    windows: list[MLFeatureWindow] = []
    for touch in touches:
        center = touch.frame
        team_id = touch.player_team_id if touch.player_team_id in (0, 1) else 0
        opp_goal_x = 105.0 if attack_dir.get(team_id, 1) > 0 else 0.0

        b_vel: list[tuple[float, float]] = []
        b_acc: list[float] = []
        b_ang: list[float] = []
        b_interp: list[int] = []
        b_aerial: list[int] = []
        b_pitch: list[Optional[tuple[float, float]]] = []
        near_d_px: list[float] = []
        near_d_m: list[Optional[float]] = []
        near_team: list[int] = []
        sec_d_px: list[float] = []
        goal_dist: list[Optional[float]] = []
        goal_bear: list[Optional[float]] = []

        for fr in range(center - radius, center + radius + 1):
            bs = ball_states.get(fr)
            if bs is None or not bs.is_main_camera or bs.segment_id != touch.segment_id:
                b_vel.append((0.0, 0.0))
                b_acc.append(0.0)
                b_ang.append(0.0)
                b_interp.append(1)
                b_aerial.append(0)
                b_pitch.append(None)
                near_d_px.append(-1.0)
                near_d_m.append(None)
                near_team.append(-1)
                sec_d_px.append(-1.0)
                goal_dist.append(None)
                goal_bear.append(None)
                continue

            b_vel.append((round(bs.vel_comp_px_s[0], 2), round(bs.vel_comp_px_s[1], 2)))
            b_acc.append(round(bs.accel_comp_px_s2, 2))
            b_ang.append(round(bs.angle_change_deg, 2))
            b_interp.append(1 if bs.source in ("interpolated", "extrapolated") else 0)
            b_aerial.append(1 if bs.is_aerial else 0)
            b_pitch.append(
                (round(bs.pitch_xy_m[0], 2), round(bs.pitch_xy_m[1], 2)) if bs.pitch_xy_m is not None else None
            )

            # Distancias a 1er y 2do jugador más cercano
            dists: list[tuple[float, Optional[float], int]] = []
            for p in players_by_frame.get(fr, []):
                if p.team_id not in (0, 1):
                    continue
                d_px = float(np.hypot(bs.cx_px - p.foot_px[0], bs.cy_px - p.foot_px[1]))
                d_m = (
                    float(np.hypot(bs.pitch_xy_m[0] - p.pitch_xy_m[0], bs.pitch_xy_m[1] - p.pitch_xy_m[1]))
                    if (bs.pitch_xy_m is not None and p.pitch_xy_m is not None)
                    else None
                )
                dists.append((d_px, d_m, p.team_id))
            dists.sort(key=lambda item: item[0])

            if dists:
                near_d_px.append(round(dists[0][0], 2))
                near_d_m.append(round(dists[0][1], 3) if dists[0][1] is not None else None)
                near_team.append(dists[0][2])
                sec_d_px.append(round(dists[1][0], 2) if len(dists) > 1 else -1.0)
            else:
                near_d_px.append(-1.0)
                near_d_m.append(None)
                near_team.append(-1)
                sec_d_px.append(-1.0)

            if bs.pitch_xy_m is not None:
                gx = opp_goal_x - bs.pitch_xy_m[0]
                gy = 34.0 - bs.pitch_xy_m[1]
                goal_dist.append(round(float(np.hypot(gx, gy)), 2))
                goal_bear.append(round(float(np.rad2deg(np.arctan2(gy, gx))), 2))
            else:
                goal_dist.append(None)
                goal_bear.append(None)

        windows.append(
            MLFeatureWindow(
                candidate_touch_id=touch.touch_id,
                center_frame=center,
                fps=round(float(fps), 2),
                window_radius=radius,
                touch_kind=touch.kind,
                ball_vel_comp_px_s=b_vel,
                ball_accel_px_s2=b_acc,
                ball_angle_deg=b_ang,
                ball_is_interpolated=b_interp,
                ball_is_aerial=b_aerial,
                ball_pitch_xy_m=b_pitch,
                nearest_player_dist_px=near_d_px,
                nearest_player_dist_m=near_d_m,
                nearest_player_team=near_team,
                second_player_dist_px=sec_d_px,
                dist_to_opp_goal_m=goal_dist,
                bearing_to_opp_goal_deg=goal_bear,
                rule_label=label_by_touch.get(touch.touch_id),
            )
        )

    return windows


def save_ml_feature_windows(
    windows: list[MLFeatureWindow],
    out_dir: Path,
    export_parquet: bool = True,
) -> dict[str, Optional[str]]:
    """Guarda `ml_windows.jsonl` siempre y `ml_windows.parquet` si `pyarrow` está instalado."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "ml_windows.jsonl"
    with open(jsonl_path, mode="w", encoding="utf-8") as f:
        for w in windows:
            f.write(json.dumps(w.to_dict(), ensure_ascii=False) + "\n")

    parquet_path_str: Optional[str] = None
    if export_parquet and windows:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            rows = [w.to_dict() for w in windows]
            table = pa.Table.from_pylist(rows)
            pq_path = out_dir / "ml_windows.parquet"
            pq.write_table(table, pq_path)
            parquet_path_str = str(pq_path)
        except ImportError:
            parquet_path_str = None

    return {"jsonl": str(jsonl_path), "parquet": parquet_path_str}
