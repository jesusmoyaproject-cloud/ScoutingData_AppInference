"""Módulo desacoplado de detección de eventos tácticos (pases completados, fallidos, intercepciones y remates)."""

from events.camera_context import (
    CameraContext,
    compute_interframe_homography,
    infer_attack_directions_and_gk_teams,
    load_camera_context,
    save_camera_context,
)
from events.config import EventDetectionConfig
from events.event_classifier import classify_events
from events.feature_exporter import extract_ml_feature_windows, save_ml_feature_windows
from events.pipeline import run_event_detection_from_memory, run_event_detection_standalone
from events.possession_fsm import FlightTransition, run_possession_fsm
from events.schemas import (
    BallFrameState,
    MLFeatureWindow,
    MatchEvent,
    PlayerFrameState,
    PossessionInterval,
    TouchCandidate,
)
from events.touch_detector import compute_compensated_ball_states, detect_touches

__all__ = [
    "BallFrameState",
    "CameraContext",
    "EventDetectionConfig",
    "FlightTransition",
    "MLFeatureWindow",
    "MatchEvent",
    "PlayerFrameState",
    "PossessionInterval",
    "TouchCandidate",
    "classify_events",
    "compute_compensated_ball_states",
    "compute_interframe_homography",
    "detect_touches",
    "extract_ml_feature_windows",
    "infer_attack_directions_and_gk_teams",
    "load_camera_context",
    "run_event_detection_from_memory",
    "run_event_detection_standalone",
    "run_possession_fsm",
    "save_camera_context",
    "save_ml_feature_windows",
]
