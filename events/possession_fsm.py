"""Módulo 2: Máquina de Estados Finitos (FSM) de posesión por segmento continuo."""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from events.config import EventDetectionConfig
from events.schemas import (
    BallFrameState,
    PlayerFrameState,
    PossessionInterval,
    PossessionState,
    TouchCandidate,
)


@dataclass(frozen=True)
class FlightTransition:
    """Representa un vuelo del balón originado en un toque de jugador hasta su resolución."""

    segment_id: int
    origin_touch: TouchCandidate
    end_frame: int
    end_touch: Optional[TouchCandidate]  # PLAYER_TOUCH, POST_REBOUND o None (DEAD/out)
    ended_dead: bool
    had_ground_bounce: bool
    is_aerial: bool


def _is_out_of_bounds(pitch_m: Optional[tuple[float, float]], margin_m: float) -> bool:
    if pitch_m is None:
        return False
    x, y = pitch_m
    return (x < -margin_m) or (x > 105.0 + margin_m) or (y < -margin_m) or (y > 68.0 + margin_m)


def run_possession_fsm(
    ball_states: dict[int, BallFrameState],
    players_by_frame: dict[int, list[PlayerFrameState]],
    touches: list[TouchCandidate],
    fps: float,
    cfg: EventDetectionConfig,
) -> tuple[dict[int, PossessionState], list[PossessionInterval], list[FlightTransition]]:
    """
    Ejecuta la FSM (`CONTROL`, `IN_FLIGHT`, `CONTESTED`, `DEAD`) por segmento de cámara principal.
    - Fusiona múltiples toques del mismo jugador (conducción / control orientado) en `CONTROL`.
    - Mantiene `IN_FLIGHT` a través de botes en el césped (`GROUND_BOUNCE`).
    - Resetea a `DEAD` en cortes de cámara, balón fuera de límites o ausencia prolongada.
    """
    eff_fps = max(float(fps), 15.0)
    max_missing_frames = max(10, int(round(cfg.max_ball_missing_s * eff_fps)))
    min_recapture_frames = max(4, int(round(0.25 * eff_fps)))
    gentle_release_speed = max(30.0, 0.45 * cfg.min_kick_speed_px_s)

    by_seg: dict[int, list[int]] = {}
    for fr, bs in ball_states.items():
        if bs.is_main_camera:
            by_seg.setdefault(bs.segment_id, []).append(fr)

    touches_by_frame: dict[int, TouchCandidate] = {t.frame: t for t in touches}
    state_by_frame: dict[int, PossessionState] = {}
    intervals: list[PossessionInterval] = []
    flights: list[FlightTransition] = []

    for seg_id, frs in sorted(by_seg.items()):
        frs.sort()
        if not frs:
            continue

        cur_state: PossessionState = "DEAD"
        owner_tid: Optional[int] = None
        owner_team: Optional[int] = None
        int_start = frs[0]
        int_touches: list[int] = []

        active_origin: Optional[TouchCandidate] = None
        flight_had_bounce = False
        flight_is_aerial = False
        prev_fr = frs[0]

        def _flush_interval(end_fr: int) -> None:
            if end_fr >= int_start:
                intervals.append(
                    PossessionInterval(
                        segment_id=seg_id,
                        start_frame=int_start,
                        end_frame=end_fr,
                        state=cur_state,
                        owner_track_id=owner_tid,
                        owner_team_id=owner_team,
                        touch_ids=tuple(int_touches),
                    )
                )

        def _switch_state(
            fr_now: int,
            new_state: PossessionState,
            new_tid: Optional[int],
            new_team: Optional[int],
            touch_id: Optional[int] = None,
        ) -> None:
            nonlocal cur_state, owner_tid, owner_team, int_start, int_touches
            if new_state == cur_state and new_tid == owner_tid and new_team == owner_team:
                if touch_id is not None:
                    int_touches.append(touch_id)
                return
            _flush_interval(fr_now - 1)
            cur_state = new_state
            owner_tid = new_tid
            owner_team = new_team
            int_start = fr_now
            int_touches = [touch_id] if touch_id is not None else []

        for fr in frs:
            bs = ball_states[fr]
            gap = fr - prev_fr

            # 1) Ausencia prolongada o balón fuera de límites -> DEAD
            if gap > max_missing_frames or _is_out_of_bounds(bs.pitch_xy_m, cfg.out_of_bounds_margin_m):
                if active_origin is not None:
                    flights.append(
                        FlightTransition(
                            segment_id=seg_id,
                            origin_touch=active_origin,
                            end_frame=prev_fr if gap > max_missing_frames else fr,
                            end_touch=None,
                            ended_dead=True,
                            had_ground_bounce=flight_had_bounce,
                            is_aerial=flight_is_aerial,
                        )
                    )
                    active_origin = None
                    flight_had_bounce = False
                    flight_is_aerial = False
                _switch_state(fr, "DEAD", None, None)
                state_by_frame[fr] = cur_state
                prev_fr = fr
                continue

            if active_origin is not None and bs.is_aerial:
                flight_is_aerial = True

            touch = touches_by_frame.get(fr)

            # 2) Procesar eventos de toque
            if touch is not None:
                if touch.kind == "GROUND_BOUNCE":
                    # Mantener IN_FLIGHT a través de botes en el césped
                    if active_origin is not None:
                        flight_had_bounce = True
                        int_touches.append(touch.touch_id)
                    state_by_frame[fr] = cur_state
                    prev_fr = fr
                    continue

                if touch.kind == "POST_REBOUND":
                    if active_origin is not None:
                        flights.append(
                            FlightTransition(
                                segment_id=seg_id,
                                origin_touch=active_origin,
                                end_frame=fr,
                                end_touch=touch,
                                ended_dead=False,
                                had_ground_bounce=flight_had_bounce,
                                is_aerial=flight_is_aerial or bs.is_aerial,
                            )
                        )
                        active_origin = None
                        flight_had_bounce = False
                        flight_is_aerial = False
                    _switch_state(fr, "IN_FLIGHT", None, None, touch.touch_id)
                    state_by_frame[fr] = cur_state
                    prev_fr = fr
                    continue

                if touch.kind == "PLAYER_TOUCH" and touch.player_track_id is not None:
                    # Si había un vuelo activo: comprobar si es recepción o mismo jugador en conducción
                    if active_origin is not None:
                        same_player = touch.player_track_id == active_origin.player_track_id
                        dist_2d = (
                            float(
                                np.hypot(
                                    touch.ball_pitch_m[0] - active_origin.ball_pitch_m[0],
                                    touch.ball_pitch_m[1] - active_origin.ball_pitch_m[1],
                                )
                            )
                            if (touch.ball_pitch_m is not None and active_origin.ball_pitch_m is not None)
                            else 0.0
                        )
                        if not (same_player and dist_2d < cfg.max_dribble_dist_m):
                            flights.append(
                                FlightTransition(
                                    segment_id=seg_id,
                                    origin_touch=active_origin,
                                    end_frame=fr,
                                    end_touch=touch,
                                    ended_dead=False,
                                    had_ground_bounce=flight_had_bounce,
                                    is_aerial=flight_is_aerial or bs.is_aerial,
                                )
                            )
                            active_origin = None
                            flight_had_bounce = False
                            flight_is_aerial = False

                    # ¿Este toque dispara un nuevo vuelo (pase/remate) o sigue en conducción/disputa?
                    if touch.nearby_opponent_count >= 1 and touch.speed_after_px_s < cfg.min_kick_speed_px_s:
                        _switch_state(fr, "CONTESTED", touch.player_track_id, touch.player_team_id, touch.touch_id)
                    elif touch.speed_after_px_s >= cfg.min_kick_speed_px_s or bs.is_aerial:
                        active_origin = touch
                        flight_had_bounce = False
                        flight_is_aerial = bs.is_aerial
                        _switch_state(fr, "IN_FLIGHT", touch.player_track_id, touch.player_team_id, touch.touch_id)
                    else:
                        _switch_state(fr, "CONTROL", touch.player_track_id, touch.player_team_id, touch.touch_id)

                    state_by_frame[fr] = cur_state
                    prev_fr = fr
                    continue

            # 3) Sin toque en este frame: verificar proximidad de control o liberación en pases rasos suaves
            p_list = players_by_frame.get(fr, [])
            if cur_state in ("CONTROL", "CONTESTED") and owner_tid is not None:
                owner_p = next((p for p in p_list if p.track_id == owner_tid), None)
                spd_now = float(np.hypot(*bs.vel_comp_px_s))
                if owner_p is not None:
                    d_px = float(np.hypot(bs.cx_px - owner_p.foot_px[0], bs.cy_px - owner_p.foot_px[1]))
                    if (d_px > cfg.release_dist_rel_h * owner_p.height_px and spd_now >= gentle_release_speed) or bs.is_aerial:
                        if active_origin is None:
                            active_origin = TouchCandidate(
                                touch_id=-fr,
                                frame=fr,
                                segment_id=seg_id,
                                kind="PLAYER_TOUCH",
                                ball_px=(bs.cx_px, bs.cy_px),
                                ball_pitch_m=bs.pitch_xy_m,
                                accel_peak_px_s2=bs.accel_comp_px_s2,
                                angle_change_deg=bs.angle_change_deg,
                                speed_before_px_s=spd_now,
                                speed_after_px_s=spd_now,
                                player_track_id=owner_tid,
                                player_team_id=owner_team,
                                player_is_gk=owner_p.is_goalkeeper,
                                contact_zone="FOOT",
                                dist_to_player_px=d_px,
                                dist_to_player_m=None,
                                nearby_opponent_count=0,
                                confidence=0.62,
                            )
                            flight_had_bounce = False
                            flight_is_aerial = bs.is_aerial
                        _switch_state(fr, "IN_FLIGHT", owner_tid, owner_team)
            elif not (bs.is_aerial and bs.z_norm > 0.22):
                # Detectar recepción suave o toma de control por proximidad (sin cancelar vuelo recién lanzado)
                nearest_p: Optional[PlayerFrameState] = None
                nearest_d_px = float("inf")
                for p in p_list:
                    if p.team_id not in (0, 1):
                        continue
                    d_px = float(np.hypot(bs.cx_px - p.foot_px[0], bs.cy_px - p.foot_px[1]))
                    if d_px <= cfg.control_radius_rel_h * p.height_px and d_px < nearest_d_px:
                        nearest_d_px = d_px
                        nearest_p = p
                if nearest_p is not None:
                    if active_origin is not None:
                        if nearest_p.track_id == active_origin.player_track_id:
                            # No recapturar el vuelo del mismo jugador durante el despegue
                            if (fr - active_origin.frame) < min_recapture_frames:
                                state_by_frame[fr] = cur_state
                                prev_fr = fr
                                continue
                            active_origin = None
                            flight_had_bounce = False
                            flight_is_aerial = False
                        else:
                            spd_now = float(np.hypot(*bs.vel_comp_px_s))
                            synth_recv = TouchCandidate(
                                touch_id=-fr,
                                frame=fr,
                                segment_id=seg_id,
                                kind="PLAYER_TOUCH",
                                ball_px=(bs.cx_px, bs.cy_px),
                                ball_pitch_m=bs.pitch_xy_m,
                                accel_peak_px_s2=bs.accel_comp_px_s2,
                                angle_change_deg=bs.angle_change_deg,
                                speed_before_px_s=spd_now,
                                speed_after_px_s=spd_now,
                                player_track_id=nearest_p.track_id,
                                player_team_id=nearest_p.team_id,
                                player_is_gk=nearest_p.is_goalkeeper,
                                contact_zone="FOOT",
                                dist_to_player_px=nearest_d_px,
                                dist_to_player_m=None,
                                nearby_opponent_count=0,
                                confidence=0.60,
                            )
                            flights.append(
                                FlightTransition(
                                    segment_id=seg_id,
                                    origin_touch=active_origin,
                                    end_frame=fr,
                                    end_touch=synth_recv,
                                    ended_dead=False,
                                    had_ground_bounce=flight_had_bounce,
                                    is_aerial=flight_is_aerial or bs.is_aerial,
                                )
                            )
                            active_origin = None
                            flight_had_bounce = False
                            flight_is_aerial = False
                    _switch_state(fr, "CONTROL", nearest_p.track_id, nearest_p.team_id)

            state_by_frame[fr] = cur_state
            prev_fr = fr

        # Cerrar cualquier vuelo abierto al final del segmento (ej. remate abierto que sale por línea de fondo)
        if active_origin is not None:
            flights.append(
                FlightTransition(
                    segment_id=seg_id,
                    origin_touch=active_origin,
                    end_frame=frs[-1],
                    end_touch=None,
                    ended_dead=True,
                    had_ground_bounce=flight_had_bounce,
                    is_aerial=flight_is_aerial,
                )
            )
        _flush_interval(frs[-1])

    return state_by_frame, intervals, flights
