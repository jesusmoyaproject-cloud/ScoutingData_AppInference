"""Esquemas de datos explícitos (dataclasses) para el pipeline de detección de eventos."""

from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional

PossessionState = Literal["CONTROL", "IN_FLIGHT", "CONTESTED", "DEAD"]
TouchKind = Literal["PLAYER_TOUCH", "GROUND_BOUNCE", "POST_REBOUND", "UNKNOWN"]
ContactZone = Literal["FOOT", "HEAD", "BODY", "NONE"]
EventType = Literal["PASS_COMPLETED", "PASS_FAILED", "INTERCEPTION", "SHOT"]
TrajectoryHeight = Literal["GROUND", "AERIAL"]


@dataclass(frozen=True)
class PlayerFrameState:
    """Estado unificado de un jugador en un frame (píxeles + plano 2D + equipo/rol)."""

    track_id: int
    class_id: int  # 1=GK, 2=Player, 3=REF
    team_id: int   # 0=TEAM_A, 1=TEAM_B, 3=REF (GK mapeado a 0 o 1)
    is_goalkeeper: bool
    bbox_xyxy: tuple[float, float, float, float]
    foot_px: tuple[float, float]
    head_px: tuple[float, float]
    pitch_xy_m: Optional[tuple[float, float]]
    vel_2d_mps: Optional[tuple[float, float]]
    confidence: float
    source: str

    @property
    def height_px(self) -> float:
        return max(1.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])


@dataclass(frozen=True)
class BallFrameState:
    """Estado cinemático y geométrico del balón en un frame."""

    frame: int
    cx_px: float
    cy_px: float
    bbox_wh: tuple[float, float]
    pitch_xy_m: Optional[tuple[float, float]]
    raw_pitch_xy_m: Optional[tuple[float, float]]
    vel_comp_px_s: tuple[float, float]
    accel_comp_px_s2: float
    angle_change_deg: float
    is_aerial: bool
    arc_id: int
    z_norm: float
    confidence: float
    source: str
    h_valid: bool
    segment_id: int
    is_main_camera: bool


@dataclass(frozen=True)
class TouchCandidate:
    """Pico cinemático del balón clasificado por contacto (jugador, bote o poste)."""

    touch_id: int
    frame: int
    segment_id: int
    kind: TouchKind
    ball_px: tuple[float, float]
    ball_pitch_m: Optional[tuple[float, float]]
    accel_peak_px_s2: float
    angle_change_deg: float
    speed_before_px_s: float
    speed_after_px_s: float
    player_track_id: Optional[int]
    player_team_id: Optional[int]
    player_is_gk: bool
    contact_zone: ContactZone
    dist_to_player_px: float
    dist_to_player_m: Optional[float]
    nearby_opponent_count: int
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PossessionInterval:
    """Intervalo continuo en un estado de la FSM de posesión."""

    segment_id: int
    start_frame: int
    end_frame: int
    state: PossessionState
    owner_track_id: Optional[int]
    owner_team_id: Optional[int]
    touch_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchEvent:
    """Evento táctico detectado (pase completado, pase fallido/intercepción o remate)."""

    event_id: int
    event_type: EventType
    segment_id: int
    start_frame: int
    end_frame: int
    timestamp_s: float
    team_id: int
    actor_track_id: int
    receiver_track_id: Optional[int]
    receiver_team_id: Optional[int]
    origin_m: Optional[tuple[float, float]]
    target_m: Optional[tuple[float, float]]
    distance_m: Optional[float]
    launch_speed_mps: Optional[float]
    trajectory_height: TrajectoryHeight
    shot_target_y_m: Optional[float]
    shot_on_target_est: Optional[bool]
    confidence: float
    h_quality: float
    origin_touch_id: int
    end_touch_id: Optional[int]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MLFeatureWindow:
    """Ventana temporal centrada en un TouchCandidate lista para entrenamiento ML futuro."""

    candidate_touch_id: int
    center_frame: int
    fps: float
    window_radius: int
    touch_kind: TouchKind
    ball_vel_comp_px_s: list[tuple[float, float]]
    ball_accel_px_s2: list[float]
    ball_angle_deg: list[float]
    ball_is_interpolated: list[int]
    ball_is_aerial: list[int]
    ball_pitch_xy_m: list[Optional[tuple[float, float]]]
    nearest_player_dist_px: list[float]
    nearest_player_dist_m: list[Optional[float]]
    nearest_player_team: list[int]
    second_player_dist_px: list[float]
    dist_to_opp_goal_m: list[Optional[float]]
    bearing_to_opp_goal_deg: list[Optional[float]]
    rule_label: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
