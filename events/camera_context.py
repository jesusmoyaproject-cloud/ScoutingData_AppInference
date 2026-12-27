"""Persistencia de contexto de cámara/segmentos, homografía inter-frame H_{t-1->t} y dirección de ataque."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np

from homography.shot_cut import ShotSegment


@dataclass(frozen=True)
class CameraContext:
    """Contexto geométrico por frame para compensación de cámara y respeto de cortes."""

    h_p2f_by_frame: dict[int, Optional[np.ndarray]]
    reproj_err_by_frame: dict[int, float]
    segments: list[ShotSegment]
    cam_pos_cm: np.ndarray
    fps: float
    frame_size: tuple[int, int]  # (fw, fh)

    def segment_for_frame(self, frame_idx: int) -> tuple[int, bool]:
        """Retorna (segment_id, is_main_camera) para un frame dado."""
        for seg in self.segments:
            if seg.start_idx <= frame_idx < seg.end_idx:
                return seg.segment_id, seg.is_main_camera
        return 0, True

    def nearest_valid_h(self, frame_idx: int, max_offset: int = 3) -> Optional[np.ndarray]:
        """Devuelve H(t) si es válida, o la H válida más cercana dentro del mismo segmento."""
        h = self.h_p2f_by_frame.get(frame_idx)
        if h is not None and np.all(np.isfinite(h)):
            return h
        seg_id, is_main = self.segment_for_frame(frame_idx)
        if not is_main:
            return None
        for d in range(1, max_offset + 1):
            for cand in (frame_idx - d, frame_idx + d):
                c_seg, c_main = self.segment_for_frame(cand)
                if c_main and c_seg == seg_id:
                    hc = self.h_p2f_by_frame.get(cand)
                    if hc is not None and np.all(np.isfinite(hc)):
                        return hc
        return None


def save_camera_context(
    out_dir: Path,
    h_p2f_by_frame: dict[int, Optional[np.ndarray]],
    segments: Sequence[ShotSegment],
    cam_pos_cm: np.ndarray,
    fps: float,
    frame_size: tuple[int, int],
    reproj_err_by_frame: Optional[dict[int, float]] = None,
) -> tuple[Path, Path]:
    """Guarda `homography_sequence.npz` y `shot_segments.json` para ejecución desacoplada de eventos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(h_p2f_by_frame.keys())
    n = len(frames)
    h_arr = np.full((n, 3, 3), np.nan, dtype=np.float64)
    valid_arr = np.zeros(n, dtype=bool)
    err_arr = np.full(n, np.nan, dtype=np.float32)

    for i, fr in enumerate(frames):
        h = h_p2f_by_frame.get(fr)
        if h is not None and np.all(np.isfinite(h)):
            h_arr[i] = h
            valid_arr[i] = True
        if reproj_err_by_frame and fr in reproj_err_by_frame:
            err_arr[i] = float(reproj_err_by_frame[fr])

    npz_path = out_dir / "homography_sequence.npz"
    np.savez_compressed(
        npz_path,
        frames=np.array(frames, dtype=np.int32),
        h_p2f=h_arr,
        h_valid=valid_arr,
        reproj_err_px=err_arr,
        cam_pos_cm=np.asarray(cam_pos_cm, dtype=np.float64),
        fps=np.array([float(fps)], dtype=np.float64),
        frame_size=np.array([int(frame_size[0]), int(frame_size[1])], dtype=np.int32),
    )

    seg_path = out_dir / "shot_segments.json"
    seg_payload = [asdict(s) for s in segments]
    seg_path.write_text(json.dumps(seg_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return npz_path, seg_path


def load_camera_context(homo_dir: Path) -> Optional[CameraContext]:
    """Carga `homography_sequence.npz` y `shot_segments.json` si existen."""
    npz_path = homo_dir / "homography_sequence.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path)
    frames = data["frames"].tolist()
    h_arr = data["h_p2f"]
    valid_arr = data["h_valid"]
    err_arr = data["reproj_err_px"]
    cam_pos = data["cam_pos_cm"].astype(np.float64)
    fps = float(data["fps"][0])
    fw, fh = int(data["frame_size"][0]), int(data["frame_size"][1])

    h_map: dict[int, Optional[np.ndarray]] = {}
    err_map: dict[int, float] = {}
    for i, fr in enumerate(frames):
        h_map[int(fr)] = h_arr[i].astype(np.float64) if bool(valid_arr[i]) else None
        if np.isfinite(err_arr[i]):
            err_map[int(fr)] = float(err_arr[i])

    seg_path = homo_dir / "shot_segments.json"
    segments: list[ShotSegment] = []
    if seg_path.exists():
        raw_segs = json.loads(seg_path.read_text(encoding="utf-8"))
        for s in raw_segs:
            segments.append(ShotSegment(**s))
    elif frames:
        segments.append(ShotSegment(0, int(min(frames)), int(max(frames)) + 1, True, 0.5, 1.0, "default"))

    return CameraContext(
        h_p2f_by_frame=h_map,
        reproj_err_by_frame=err_map,
        segments=segments,
        cam_pos_cm=cam_pos,
        fps=fps,
        frame_size=(fw, fh),
    )


def compute_interframe_homography(
    h_prev: Optional[np.ndarray],
    h_curr: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Calcula H_{t-1 -> t} = H_p2f(t) @ inv(H_p2f(t-1)) para compensar movimiento de cámara."""
    if h_prev is None or h_curr is None:
        return None
    if not (np.all(np.isfinite(h_prev)) and np.all(np.isfinite(h_curr))):
        return None
    try:
        h_delta = h_curr @ np.linalg.inv(h_prev)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(h_delta)) or abs(h_delta[2, 2]) < 1e-9:
        return None
    return h_delta / h_delta[2, 2]


def warp_point_2d(pt_xy: tuple[float, float], h_mat: np.ndarray) -> Optional[tuple[float, float]]:
    """Transforma un punto (x, y) mediante una matriz 3x3."""
    vec = h_mat @ np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    if abs(vec[2]) < 1e-9 or not np.all(np.isfinite(vec)):
        return None
    return (float(vec[0] / vec[2]), float(vec[1] / vec[2]))


def infer_attack_directions_and_gk_teams(
    players_by_frame: dict[int, list[Any]],
    pitch_length_m: float = 105.0,
) -> tuple[dict[int, int], dict[int, int]]:
    """
    Infiere automáticamente:
      - `attack_dir`: `{0: +1|-1, 1: +1|-1}` donde `+1` significa atacar hacia X=105m y `-1` hacia X=0m.
      - `gk_team_map`: `{gk_track_id: 0|1}` asociando cada portero al equipo cuyo arco defiende.
    """
    team_xs: dict[int, list[float]] = {0: [], 1: []}
    gk_xs: dict[int, list[float]] = {}

    for p_list in players_by_frame.values():
        for p in p_list:
            if p.pitch_xy_m is None:
                continue
            xm = float(p.pitch_xy_m[0])
            if not np.isfinite(xm):
                continue
            if p.is_goalkeeper:
                gk_xs.setdefault(p.track_id, []).append(xm)
            elif p.team_id in (0, 1):
                team_xs[p.team_id].append(xm)

    med_0 = float(np.median(team_xs[0])) if team_xs[0] else pitch_length_m * 0.35
    med_1 = float(np.median(team_xs[1])) if team_xs[1] else pitch_length_m * 0.65

    # El equipo cuya mediana está más a la izquierda defiende X=0 y ataca hacia X=105 (+1)
    if med_0 <= med_1:
        attack_dir = {0: 1, 1: -1}
    else:
        attack_dir = {0: -1, 1: 1}

    gk_team_map: dict[int, int] = {}
    mid_x = 0.5 * pitch_length_m
    for gk_tid, xs in gk_xs.items():
        if not xs:
            continue
        gk_med_x = float(np.median(xs))
        # Si el portero está en el lado izquierdo (< 52.5m), defiende X=0 -> pertenece al equipo con attack_dir == +1
        if gk_med_x < mid_x:
            gk_team_map[gk_tid] = 0 if attack_dir[0] == 1 else 1
        else:
            gk_team_map[gk_tid] = 0 if attack_dir[0] == -1 else 1

    return attack_dir, gk_team_map
