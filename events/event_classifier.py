"""Módulo 3: Clasificador de Pases (completados/fallidos/intercepciones) y Remates usando reglas + geometría 2D."""

from typing import Optional
import numpy as np

from events.config import EventDetectionConfig
from events.possession_fsm import FlightTransition
from events.schemas import (
    BallFrameState,
    EventType,
    MatchEvent,
    PlayerFrameState,
    TrajectoryHeight,
)


def _is_likely_id_switch(
    actor_tid: int,
    receiver_tid: int,
    start_frame: int,
    end_frame: int,
    players_by_frame: dict[int, list[PlayerFrameState]],
    cfg: EventDetectionConfig,
) -> bool:
    """Detecta si actor -> receiver del mismo equipo es en realidad un ID switch del mismo jugador."""
    if actor_tid == receiver_tid:
        return True
    if end_frame - start_frame > cfg.id_switch_max_gap_frames * 3:
        return False

    # Buscar último frame de actor_tid y primer frame de receiver_tid alrededor del tramo
    last_actor: Optional[tuple[int, Optional[tuple[float, float]]]] = None
    first_recv: Optional[tuple[int, Optional[tuple[float, float]]]] = None

    for fr in range(max(0, start_frame - 2), end_frame + 3):
        for p in players_by_frame.get(fr, []):
            if p.track_id == actor_tid:
                last_actor = (fr, p.pitch_xy_m)
            if p.track_id == receiver_tid and first_recv is None:
                first_recv = (fr, p.pitch_xy_m)

    if last_actor is None or first_recv is None:
        return False
    gap = first_recv[0] - last_actor[0]
    if -2 <= gap <= cfg.id_switch_max_gap_frames:
        p_a, p_b = last_actor[1], first_recv[1]
        if p_a is not None and p_b is not None:
            if float(np.hypot(p_a[0] - p_b[0], p_a[1] - p_b[1])) <= cfg.id_switch_max_dist_m:
                return True
    return False


def _ray_goal_intersection_y(
    origin_m: tuple[float, float],
    target_m: tuple[float, float],
    goal_x_m: float,
) -> Optional[float]:
    """Calcula la coordenada Y donde el rayo `origin_m -> target_m` cruza la línea de gol `x = goal_x_m`."""
    dx = target_m[0] - origin_m[0]
    dy = target_m[1] - origin_m[1]
    if abs(dx) < 1e-4:
        return None
    s = (goal_x_m - origin_m[0]) / dx
    if s <= 0.0:
        return None  # El balón se aleja de la portería rival
    return float(origin_m[1] + s * dy)


def classify_events(
    flights: list[FlightTransition],
    ball_states: dict[int, BallFrameState],
    players_by_frame: dict[int, list[PlayerFrameState]],
    attack_dir: dict[int, int],
    fps: float,
    cfg: EventDetectionConfig,
) -> list[MatchEvent]:
    """
    Clasifica cada `FlightTransition` en `SHOT`, `PASS_COMPLETED`, `INTERCEPTION` o `PASS_FAILED`.
    Usa las coordenadas 2D de origen/destino (ya aplanadas y corregidas por paralaje 3D en parábolas)
    y degrada con seguridad cuando faltan homografías puntuales.
    """
    eff_fps = max(float(fps), 15.0)
    events: list[MatchEvent] = []
    next_event_id = 1

    for fl in flights:
        orig = fl.origin_touch
        if orig.player_track_id is None or orig.player_team_id not in (0, 1):
            continue

        start_fr = orig.frame
        end_fr = fl.end_frame
        if end_fr <= start_fr:
            continue

        actor_tid = orig.player_track_id
        actor_team = orig.player_team_id
        goal_x_m = 105.0 if attack_dir.get(actor_team, 1) > 0 else 0.0

        # Obtener origen y destino 2D (preferir ball_states ya aplanado si es parábola aérea)
        bs_start = ball_states.get(start_fr)
        bs_end = ball_states.get(end_fr)
        origin_m = (bs_start.pitch_xy_m if bs_start is not None else None) or orig.ball_pitch_m
        target_m = (bs_end.pitch_xy_m if bs_end is not None else None) or (
            fl.end_touch.ball_pitch_m if fl.end_touch is not None else None
        )

        # Calidad de homografía en el intervalo del evento
        span_frs = [fr for fr in range(start_fr, end_fr + 1) if fr in ball_states]
        h_quality = (
            float(sum(1 for fr in span_frs if ball_states[fr].h_valid)) / float(len(span_frs))
            if span_frs
            else 0.0
        )

        dt_s = max(1, end_fr - start_fr) / eff_fps
        dist_m: Optional[float] = None
        launch_speed_mps: Optional[float] = None
        if origin_m is not None and target_m is not None:
            dist_m = float(np.hypot(target_m[0] - origin_m[0], target_m[1] - origin_m[1]))
            launch_speed_mps = dist_m / dt_s

        traj_height: TrajectoryHeight = "AERIAL" if (fl.is_aerial or (bs_start is not None and bs_start.is_aerial)) else "GROUND"

        recv_tid = fl.end_touch.player_track_id if (fl.end_touch is not None and fl.end_touch.kind == "PLAYER_TOUCH") else None
        recv_team = fl.end_touch.player_team_id if (fl.end_touch is not None and fl.end_touch.kind == "PLAYER_TOUCH") else None
        recv_is_gk = fl.end_touch.player_is_gk if (fl.end_touch is not None and fl.end_touch.kind == "PLAYER_TOUCH") else False
        ended_post = fl.end_touch is not None and fl.end_touch.kind == "POST_REBOUND"

        # 1) Evaluar si es REMATE (SHOT)
        # Evaluar hacia el arco al que apunta realmente el disparo (evita fallar si attack_dir
        # fue ambiguo en un clip corto donde ambos equipos jugaron en la misma mitad).
        is_shot = False
        shot_y_m: Optional[float] = None
        shot_on_target: Optional[bool] = None
        notes = ""

        if origin_m is not None and target_m is not None:
            dx_shot = target_m[0] - origin_m[0]
            cand_goal_x = 105.0 if dx_shot > 0.0 else (0.0 if dx_shot < 0.0 else goal_x_m)
            dist_to_goal_m = float(np.hypot(cand_goal_x - origin_m[0], 34.0 - origin_m[1]))
            shot_y_m = _ray_goal_intersection_y(origin_m, target_m, cand_goal_x)
            in_goal_cone = (
                shot_y_m is not None
                and (cfg.goal_y_min_m - cfg.goal_margin_m) <= shot_y_m <= (cfg.goal_y_max_m + cfg.goal_margin_m)
            )
            approached_goal = (
                abs(cand_goal_x - target_m[0]) <= cfg.shot_approach_goal_x_m
                or abs(cand_goal_x - target_m[0]) < abs(cand_goal_x - origin_m[0]) - 4.0
            )
            fast_enough = (launch_speed_mps is not None and launch_speed_mps >= cfg.shot_min_speed_mps) or (
                orig.speed_after_px_s >= cfg.shot_min_speed_px_s
            )
            gk_save = recv_is_gk and recv_team is not None and recv_team != actor_team
            aerial_exit_shot = fl.is_aerial and fl.ended_dead and (dist_m is not None and dist_m >= 5.0)
            received_by_teammate = recv_tid is not None and recv_team == actor_team
            # Si el balón no salió por línea de fondo ni tocó poste ni fue atajado por el arquero
            # (es decir, fue interceptado por un jugador de campo rival), exigir disparo potente
            # y con dirección cercana al arco para no confundir un pase interceptado con un remate.
            blocked_shot = (
                recv_tid is not None
                and not received_by_teammate
                and not gk_save
                and not fl.ended_dead
                and not ended_post
            )
            blocked_shot_valid = (
                (launch_speed_mps is not None and launch_speed_mps >= max(cfg.shot_min_speed_mps * 1.5, 12.0))
                and shot_y_m is not None
                and (cfg.goal_y_min_m - 2.0) <= shot_y_m <= (cfg.goal_y_max_m + 2.0)
            )
            min_shot_dist_ok = dist_m is not None and dist_m >= cfg.min_pass_dist_m

            if (
                not received_by_teammate
                and min_shot_dist_ok
                and dist_to_goal_m <= cfg.shot_max_dist_m
                and in_goal_cone
                and approached_goal
                and (
                    (blocked_shot and blocked_shot_valid)
                    or (not blocked_shot and (fast_enough or ended_post or gk_save or aerial_exit_shot))
                )
            ):
                is_shot = True
                shot_on_target = bool(
                    shot_y_m is not None and cfg.goal_y_min_m <= shot_y_m <= cfg.goal_y_max_m
                )
                if ended_post:
                    notes = "post_rebound"
                elif gk_save:
                    notes = "gk_save"
                elif fl.ended_dead:
                    notes = "off_target_or_over_crossbar" if not shot_on_target else "over_crossbar_or_goal"

        event_type: Optional[EventType] = None
        if is_shot:
            event_type = "SHOT"
        elif recv_tid is not None and recv_team in (0, 1):
            if recv_team == actor_team:
                # Filtrar conducciones / ID switches del mismo jugador
                if _is_likely_id_switch(actor_tid, recv_tid, start_fr, end_fr, players_by_frame, cfg):
                    continue
                if dist_m is not None and dist_m < cfg.min_pass_dist_m:
                    continue
                event_type = "PASS_COMPLETED"
            else:
                if dist_m is not None and dist_m < cfg.min_pass_dist_m:
                    continue
                event_type = "INTERCEPTION"
        elif fl.ended_dead:
            if dist_m is not None and dist_m >= cfg.min_pass_dist_m:
                event_type = "PASS_FAILED"
                notes = "out_of_play"

        if event_type is None:
            continue

        conf_base = orig.confidence
        if fl.end_touch is not None:
            conf_base = 0.5 * (orig.confidence + fl.end_touch.confidence)
        conf_final = float(np.clip(conf_base * (0.65 + 0.35 * h_quality), 0.20, 0.99))

        events.append(
            MatchEvent(
                event_id=next_event_id,
                event_type=event_type,
                segment_id=fl.segment_id,
                start_frame=start_fr,
                end_frame=end_fr,
                timestamp_s=round(start_fr / eff_fps, 2),
                team_id=actor_team,
                actor_track_id=actor_tid,
                receiver_track_id=recv_tid,
                receiver_team_id=recv_team,
                origin_m=(round(origin_m[0], 2), round(origin_m[1], 2)) if origin_m is not None else None,
                target_m=(round(target_m[0], 2), round(target_m[1], 2)) if target_m is not None else None,
                distance_m=round(dist_m, 2) if dist_m is not None else None,
                launch_speed_mps=round(launch_speed_mps, 2) if launch_speed_mps is not None else None,
                trajectory_height=traj_height,
                shot_target_y_m=round(shot_y_m, 2) if shot_y_m is not None else None,
                shot_on_target_est=shot_on_target,
                confidence=round(conf_final, 3),
                h_quality=round(h_quality, 3),
                origin_touch_id=orig.touch_id,
                end_touch_id=fl.end_touch.touch_id if fl.end_touch is not None else None,
                notes=notes,
            )
        )
        next_event_id += 1

    return events
