"""Configuración centralizada y tipada para el módulo de detección de eventos (pases y remates)."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EventDetectionConfig:
    """Parámetros configurables para detección de toques, FSM de posesión, pases, remates y ML."""

    enabled: bool = True
    export_debug_video: bool = True
    export_ml_windows: bool = True
    export_parquet_if_available: bool = True

    # Módulo 1: Cinemática compensada y detección de toques (espacio de píxeles)
    vel_smooth_window_s: float = 0.12
    accel_peak_thresh_px_s2: float = 950.0
    angle_peak_thresh_deg: float = 38.0
    min_speed_for_angle_px_s: float = 65.0
    min_touch_sep_s: float = 0.18
    contact_window_frames: int = 2
    contact_radius_rel_h: float = 0.55       # radio de contacto como fracción de altura bbox del jugador
    contact_radius_min_px: float = 18.0
    contact_radius_max_px: float = 75.0
    contact_max_dist_m: float = 2.6          # validación secundaria en 2D si hay H válida
    post_rebound_radius_m: float = 2.0
    bounce_min_vy_flip_px_s: float = 45.0

    # Módulo 2: Máquina de estados de posesión (FSM)
    control_radius_rel_h: float = 0.70
    control_radius_m: float = 2.2
    release_dist_rel_h: float = 0.95
    min_kick_speed_px_s: float = 110.0
    max_dribble_dist_m: float = 5.0
    contested_radius_m: float = 2.2
    max_ball_missing_s: float = 1.6
    out_of_bounds_margin_m: float = 1.8

    # Módulo 3: Clasificador de pases y remates (geometría 2D)
    min_pass_dist_m: float = 3.5
    id_switch_max_gap_frames: int = 5
    id_switch_max_dist_m: float = 1.8
    shot_max_dist_m: float = 38.0
    shot_min_speed_mps: float = 7.5
    shot_min_speed_px_s: float = 150.0
    goal_y_min_m: float = 30.34              # 34.0 - 7.32 / 2
    goal_y_max_m: float = 37.66              # 34.0 + 7.32 / 2
    goal_margin_m: float = 6.5               # incluye remates desviados (shot_on_target_est mantiene postes reales)
    shot_approach_goal_x_m: float = 24.0     # el balón debe acercarse al área rival

    # Módulo 4: Ventana temporal para ML futuro
    ml_window_radius_frames: int = 15

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "EventDetectionConfig":
        raw = cfg.get("events", cfg)
        if not isinstance(raw, dict):
            raw = {}
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for field_name in defaults.__dataclass_fields__:
            if field_name in raw:
                default_val = getattr(defaults, field_name)
                if isinstance(default_val, bool):
                    kwargs[field_name] = bool(raw[field_name])
                elif isinstance(default_val, int):
                    kwargs[field_name] = int(raw[field_name])
                elif isinstance(default_val, float):
                    kwargs[field_name] = float(raw[field_name])
                else:
                    kwargs[field_name] = raw[field_name]
        return cls(**kwargs)
