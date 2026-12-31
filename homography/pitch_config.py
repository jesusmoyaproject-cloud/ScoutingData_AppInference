"""Configuración geométrica de cancha FIFA (105x68m), diccionario de keypoints y arco D."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class SoccerPitchConfiguration:
    """Medidas FIFA en cm (105 x 68 m), estructura de Roboflow/sports."""

    width: int = 6800
    length: int = 10500
    penalty_box_width: int = 4032
    penalty_box_length: int = 1650
    goal_box_width: int = 1832
    goal_box_length: int = 550
    centre_circle_radius: int = 915
    penalty_spot_distance: int = 1100
    corner_arc_radius: int = 100

    @property
    def vertices(self) -> List[Tuple[float, float]]:
        return [
            (0.0, 0.0),  # 1
            (0.0, (self.width - self.penalty_box_width) / 2.0),  # 2
            (0.0, (self.width - self.goal_box_width) / 2.0),  # 3
            (0.0, (self.width + self.goal_box_width) / 2.0),  # 4
            (0.0, (self.width + self.penalty_box_width) / 2.0),  # 5
            (0.0, float(self.width)),  # 6
            (float(self.goal_box_length), (self.width - self.goal_box_width) / 2.0),  # 7
            (float(self.goal_box_length), (self.width + self.goal_box_width) / 2.0),  # 8
            (float(self.penalty_spot_distance), self.width / 2.0),  # 9 (penal izq.)
            (float(self.penalty_box_length), (self.width - self.penalty_box_width) / 2.0),  # 10
            (float(self.penalty_box_length), (self.width - self.goal_box_width) / 2.0),  # 11
            (float(self.penalty_box_length), (self.width + self.goal_box_width) / 2.0),  # 12
            (float(self.penalty_box_length), (self.width + self.penalty_box_width) / 2.0),  # 13
            (self.length / 2.0, 0.0),  # 14
            (self.length / 2.0, self.width / 2.0 - self.centre_circle_radius),  # 15
            (self.length / 2.0, self.width / 2.0 + self.centre_circle_radius),  # 16
            (self.length / 2.0, float(self.width)),  # 17
            (self.length - self.penalty_box_length, (self.width - self.penalty_box_width) / 2.0),  # 18
            (self.length - self.penalty_box_length, (self.width - self.goal_box_width) / 2.0),  # 19
            (self.length - self.penalty_box_length, (self.width + self.goal_box_width) / 2.0),  # 20
            (self.length - self.penalty_box_length, (self.width + self.penalty_box_width) / 2.0),  # 21
            (float(self.length - self.penalty_spot_distance), self.width / 2.0),  # 22 (penal der.)
            (float(self.length - self.goal_box_length), (self.width - self.goal_box_width) / 2.0),  # 23
            (float(self.length - self.goal_box_length), (self.width + self.goal_box_width) / 2.0),  # 24
            (float(self.length), 0.0),  # 25
            (float(self.length), (self.width - self.penalty_box_width) / 2.0),  # 26
            (float(self.length), (self.width - self.goal_box_width) / 2.0),  # 27
            (float(self.length), (self.width + self.goal_box_width) / 2.0),  # 28
            (float(self.length), (self.width + self.penalty_box_width) / 2.0),  # 29
            (float(self.length), float(self.width)),  # 30
            (self.length / 2.0 - self.centre_circle_radius, self.width / 2.0),  # 31
            (self.length / 2.0 + self.centre_circle_radius, self.width / 2.0),  # 32
        ]

    edges: List[Tuple[int, int]] = field(default_factory=lambda: [
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8),
        (10, 11), (11, 12), (12, 13), (14, 15), (15, 16),
        (16, 17), (18, 19), (19, 20), (20, 21), (23, 24),
        (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
        (1, 14), (2, 10), (3, 7), (4, 8), (5, 13), (6, 17),
        (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
    ])

    @property
    def edges_1based(self) -> List[Tuple[int, int]]:
        return self.edges

    labels: List[str] = field(default_factory=lambda: [
        "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
        "11", "12", "13", "15", "16", "17", "18", "20", "21", "22",
        "23", "24", "25", "26", "27", "28", "29", "30", "31", "32",
        "14", "19",
    ])


CONFIG = SoccerPitchConfiguration()


def build_keypoint_dict(config: SoccerPitchConfiguration | None = None) -> Dict[str, Tuple[float, float]]:
    """Diccionario etiqueta -> (x_cm, y_cm) con 11, 12, 21 y 22 mapeados al arco D."""
    cfg = config or CONFIG
    kpt_dict: Dict[str, Tuple[float, float]] = dict(zip(cfg.labels, cfg.vertices))
    d_arc_dy = float(np.sqrt(
        max(0.0, cfg.centre_circle_radius ** 2 - (cfg.penalty_box_length - cfg.penalty_spot_distance) ** 2)
    ))
    kpt_dict["11"] = (float(cfg.penalty_box_length), cfg.width / 2.0 - d_arc_dy)
    kpt_dict["12"] = (float(cfg.penalty_box_length), cfg.width / 2.0 + d_arc_dy)
    kpt_dict["21"] = (float(cfg.length - cfg.penalty_box_length), cfg.width / 2.0 - d_arc_dy)
    kpt_dict["22"] = (float(cfg.length - cfg.penalty_box_length), cfg.width / 2.0 + d_arc_dy)
    return kpt_dict


KEYPOINT_DICT: Dict[str, Tuple[float, float]] = build_keypoint_dict(CONFIG)

MODEL_KEYPOINT_LABELS: List[str] = [
    "01", "02", "03", "04", "05", "06", "07", "08", "10",
    "11", "12", "13", "15", "16", "17", "18", "20", "21", "22",
    "23", "25", "26", "27", "28", "29", "30", "31", "32",
    "14", "19",
]
MODEL_VERTICES = np.array([KEYPOINT_DICT[l] for l in MODEL_KEYPOINT_LABELS], dtype=np.float32)

VERTICAL_CHAINS: List[List[str]] = [
    ["01", "02", "03", "04", "05", "06"],
    ["10", "11", "12", "13"],
    ["15", "16", "17", "18"],
    ["20", "21", "22", "23"],
    ["27", "28", "29", "30", "31", "32"],
]
