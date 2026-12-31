"""Suite de tests unitarios y de regresión para el pipeline de Computer Vision."""

from pathlib import Path
import json
import numpy as np
import pytest

from common.config_loader import load_config, parse_imgsz
from combined.aerial_physics import flatten_ball_for_2d, project_px_to_m
from combined.gpu_preprocess import build_shared_gpu_tensors, compute_letterbox_meta, unscale_boxes_xyxy, unscale_keypoints_xy
from combined.json_exporter import export_tracking_and_metadata_json
from combined.pipeline import _predict_batch_safe, _read_engine_metadata
from combined.smoothing import smooth_player_2d_tracks
from events.camera_context import CameraContext
from events.config import EventDetectionConfig
from events.pipeline import run_event_detection_from_memory
from homography.geometry import ViewTransformer
from homography.pitch_config import CONFIG, MODEL_VERTICES
from homography.ptz_model import ptz_to_homography
from homography.shot_cut import ShotSegment
from player.team_classifier import fit_team_classifier_from_samples

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("profile", ["engine.yaml", "pt.yaml", "openvino.yaml"])
def test_config_inheritance_and_overrides(profile: str, tmp_path: Path) -> None:
    cfg = load_config(
        config_path=str(ROOT_DIR / "configs" / profile),
        task="all",
        output_dir_override=str(tmp_path / "out"),
        max_frames_override=120,
    )
    assert cfg["homography"]["method"] == "ptz"
    assert cfg["ball"]["conf"] == pytest.approx(0.20)
    assert cfg["events"]["enabled"] is True
    assert cfg["inference"]["max_frames"] == 120
    assert Path(cfg["task_output_dir"]).exists()


def test_no_video_flag_disables_all_video_generation(tmp_path: Path) -> None:
    cfg_default = load_config(
        config_path=str(ROOT_DIR / "configs" / "engine.yaml"),
        task="all",
        output_dir_override=str(tmp_path / "out_default"),
    )
    assert cfg_default["combined"]["render_video"] is True
    assert cfg_default["homography"]["write_video"] is True

    cfg_no_vid = load_config(
        config_path=str(ROOT_DIR / "configs" / "engine.yaml"),
        task="all",
        output_dir_override=str(tmp_path / "out_novid"),
        no_video=True,
    )
    assert cfg_no_vid["inference"]["write_raw_video"] is False
    assert cfg_no_vid["ball"]["postprocess"]["render_video"] is False
    assert cfg_no_vid["player"]["postprocess"]["render_video"] is False
    assert cfg_no_vid["homography"]["write_video"] is False
    assert cfg_no_vid["homography"]["debug"]["export_comparison_video"] is False
    assert cfg_no_vid["homography"]["debug"]["export_expanded_video"] is False
    assert cfg_no_vid["combined"]["render_video"] is False
    assert cfg_no_vid["events"]["export_debug_video"] is False


def test_events_task_does_not_require_yolo_models(tmp_path: Path) -> None:
    minimal_yaml = tmp_path / "events_only.yaml"
    minimal_yaml.write_text("name: test\nvideo: dummy.mp4\nevents:\n  enabled: true\n", encoding="utf-8")
    cfg = load_config(
        config_path=str(minimal_yaml),
        task="events",
        output_dir_override=str(tmp_path / "out"),
    )
    assert cfg["model"] is None
    assert cfg["events"]["enabled"] is True


def test_ptz_homography_roundtrip_consistency() -> None:
    cam_pos_cm = np.array([5250.0, 9500.0, 1800.0], dtype=np.float64)
    h_p2f = ptz_to_homography(
        cam_pos_cm=cam_pos_cm,
        pan_deg=0.0,
        tilt_deg=-20.0,
        focal_px=1400.0,
        fw=1920,
        fh=1080,
    )
    vt_p2f = ViewTransformer.from_matrix(h_p2f)
    vt_f2p = vt_p2f.inverse()

    sample_pts = MODEL_VERTICES[:8].astype(np.float32)
    px = vt_p2f.transform_points(sample_pts)
    recovered = vt_f2p.transform_points(px)
    np.testing.assert_allclose(recovered, sample_pts, atol=1e-2)

    m_pt = project_px_to_m(vt_f2p, float(px[0, 0]), float(px[0, 1]))
    assert m_pt is not None
    np.testing.assert_allclose(m_pt, sample_pts[0] / 100.0, atol=1e-3)


def test_team_classifier_from_samples_without_video_io() -> None:
    h, w = 360, 640
    frame = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)  # césped verde
    # Jugador 1: camiseta roja (BGR)
    frame[100:180, 100:140] = (20, 20, 220)
    # Jugador 2: camiseta azul (BGR)
    frame[100:180, 300:340] = (220, 30, 20)

    sampled = {fr: (frame, 0.5, 0.5) for fr in range(0, 20, 2)}
    players_by_f = {
        fr: [
            {"track_id": 1, "class_id": 2, "x1": 200.0, "y1": 200.0, "x2": 280.0, "y2": 360.0},
            {"track_id": 2, "class_id": 2, "x1": 600.0, "y1": 200.0, "x2": 680.0, "y2": 360.0},
        ]
        for fr in range(0, 20, 2)
    }
    clf = fit_team_classifier_from_samples(sampled, players_by_f)
    assignments = clf.get_track_assignments()
    assert set(assignments.keys()) == {1, 2}
    assert assignments[1] != assignments[2]


def test_smooth_players_and_events_from_memory(tmp_path: Path) -> None:
    cam_pos_cm = np.array([5250.0, 9500.0, 1800.0], dtype=np.float64)
    h_p2f = ptz_to_homography(cam_pos_cm, pan_deg=0.0, tilt_deg=-20.0, focal_px=1400.0, fw=1920, fh=1080)
    vt_p2f = ViewTransformer.from_matrix(h_p2f)
    vt_f2p = vt_p2f.inverse()

    n_frames = 30
    h_by_f = {fr: h_p2f for fr in range(n_frames)}
    f2p_by_f = {fr: vt_f2p for fr in range(n_frames)}

    players_by_f = {}
    ball_by_f = {}
    for fr in range(n_frames):
        p1_cm = np.array([[4500.0 + fr * 5.0, 3400.0]], dtype=np.float32)
        p2_cm = np.array([[5800.0, 3400.0]], dtype=np.float32)
        b_cm = np.array([[4500.0 + (fr / (n_frames - 1)) * 1300.0, 3400.0]], dtype=np.float32)
        p1_px = vt_p2f.transform_points(p1_cm)[0]
        p2_px = vt_p2f.transform_points(p2_cm)[0]
        b_px = vt_p2f.transform_points(b_cm)[0]
        players_by_f[fr] = [
            {
                "track_id": 10, "class_id": 2, "source": "observed", "confidence": 0.9,
                "x1": float(p1_px[0] - 15), "y1": float(p1_px[1] - 60),
                "x2": float(p1_px[0] + 15), "y2": float(p1_px[1]),
                "cx": float(p1_px[0]), "cy": float(p1_px[1] - 30), "foot_y": float(p1_px[1]),
            },
            {
                "track_id": 20, "class_id": 2, "source": "observed", "confidence": 0.9,
                "x1": float(p2_px[0] - 15), "y1": float(p2_px[1] - 60),
                "x2": float(p2_px[0] + 15), "y2": float(p2_px[1]),
                "cx": float(p2_px[0]), "cy": float(p2_px[1] - 30), "foot_y": float(p2_px[1]),
            },
        ]
        ball_by_f[fr] = {
            "source": "observed", "confidence": 0.9,
            "x1": float(b_px[0] - 5), "y1": float(b_px[1] - 5),
            "x2": float(b_px[0] + 5), "y2": float(b_px[1] + 5),
            "cx": float(b_px[0]), "cy": float(b_px[1]),
        }

    smooth_2d = smooth_player_2d_tracks(players_by_f, f2p_by_f, fps=30.0, min_track_frames=10)
    assert len(smooth_2d) == 2 * n_frames

    ball_2d, _ = flatten_ball_for_2d(ball_by_f, f2p_by_f, fps=30.0, cam_pos_cm=cam_pos_cm)
    for fr, entry in ball_2d.items():
        if entry.get("pitch_m") is None:
            pm = project_px_to_m(f2p_by_f[fr], entry["cx"], entry["cy"])
            if pm is not None:
                entry["pitch_m"] = (float(pm[0]), float(pm[1]))

    cam_ctx = CameraContext(
        h_p2f_by_frame=h_by_f,
        reproj_err_by_frame={},
        segments=[ShotSegment(0, 0, n_frames, True, 0.5, 1.0, "test")],
        cam_pos_cm=cam_pos_cm,
        fps=30.0,
        frame_size=(1920, 1080),
    )
    res = run_event_detection_from_memory(
        ball_raw_by_frame=ball_by_f,
        ball_2d_by_frame=ball_2d,
        players_by_frame_raw=players_by_f,
        smooth_players_2d=smooth_2d,
        team_by_track={10: 0, 20: 0},
        cam_ctx=cam_ctx,
        events_out_dir=tmp_path / "events",
        cfg=EventDetectionConfig(export_debug_video=False, export_ml_windows=True),
        write_debug_video=False,
    )
    assert Path(res["events_csv"]).exists()
    assert Path(res["events_json"]).exists()
    assert "total_touches" in res

    # Validar exportación del contrato JSON 2D (`tracking_output.json` y `match_metadata.json`)
    team_log = {
        "clustering_mode": "lab_ab",
        "chroma_spread": 25.0,
        "teams": {
            "TEAM_A": {"display_hex": "#1d4ed8", "raw_hex": "#1d4ed8", "display_bgr": [216, 78, 29], "track_count": 2},
            "TEAM_B": {"display_hex": "#d97706", "raw_hex": "#d97706", "display_bgr": [6, 119, 217], "track_count": 0},
        },
    }
    tracking_p, metadata_p = export_tracking_and_metadata_json(
        out_dir=tmp_path / "all",
        video_path="partido_test.mp4",
        fps=30.0,
        frame_size=(1920, 1080),
        processed_frames=n_frames,
        frame_stride=1,
        players_by_f=players_by_f,
        smooth_players_2d=smooth_2d,
        ball_2d_by_f=ball_2d,
        h_p2f_by_frame=h_by_f,
        f2p_by_frame=f2p_by_f,
        team_by_track={10: 0, 20: 0},
        team_log=team_log,
        events_list=[],
        events_metrics=res,
        inference_summary={"profile": "engine", "homography_method": "ptz"},
    )
    assert tracking_p.name == "tracking_output.json" and tracking_p.exists()
    assert metadata_p.name == "match_metadata.json" and metadata_p.exists()

    t_data = json.loads(tracking_p.read_text(encoding="utf-8"))
    m_data = json.loads(metadata_p.read_text(encoding="utf-8"))

    # Contrato Frontend `validateTrackingJsonContract` + `match_metadata.json`
    assert isinstance(t_data["metadata"], dict)
    assert t_data["metadata"]["fps"] == pytest.approx(30.0)
    assert t_data["metadata"]["pitch"]["dimensions_m"]["length"] == pytest.approx(105.0)
    assert t_data["metadata"]["teams"]["0"]["primary_color_hex"] == "#1d4ed8"
    assert len(t_data["frames"]) == n_frames
    fr0 = t_data["frames"][0]
    assert fr0["homography"]["valid"] is True
    assert len(fr0["players"]) == 2
    assert fr0["ball"] is not None

    # Verificar que H en tracking_output.json proyecta píxeles -> METROS (0..105, 0..68)
    H = np.array(fr0["homography"]["matrix"], dtype=np.float64)
    p0 = fr0["players"][0]
    vec = H @ np.array([p0["pixel_x"], p0["pixel_y"], 1.0])
    proj_x_m, proj_y_m = vec[0] / vec[2], vec[1] / vec[2]
    assert abs(proj_x_m - 45.0) < 0.2
    assert abs(proj_y_m - 34.0) < 0.2

    assert m_data["match_info"]["video_name"] == "partido_test.mp4"
    assert m_data["pitch"]["dimensions_m"]["width"] == pytest.approx(68.0)
    assert "0" in m_data["teams"] and "1" in m_data["teams"]
    assert "possession_stats" in m_data and "inference" in m_data


def test_parse_imgsz_and_static_batch_padding(tmp_path: Path) -> None:
    assert parse_imgsz(1280) == 1280
    assert parse_imgsz([736, 1280]) == (736, 1280)
    assert parse_imgsz("544,960") == (544, 960)

    cfg = load_config(
        config_path=str(ROOT_DIR / "configs" / "engine.yaml"),
        task="all",
        output_dir_override=str(tmp_path / "out_batch"),
        batch_size_override=16,
        homo_stride_override=10,
    )
    assert cfg["inference"]["batch_size"] == 16
    assert cfg["inference"]["frame_stride"] == 1
    assert cfg["homography"]["yolo_stride"] == 10

    calls: list[int] = []

    class _DummyEngineModel:
        def predict(self, batch_in, **kwargs):
            calls.append(len(batch_in))
            return [f"res_{i}" for i in range(len(batch_in))]

    dummy_frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(3)]
    out = _predict_batch_safe(
        _DummyEngineModel(),
        dummy_frames,
        imgsz=(736, 1280),
        conf=0.25,
        device=0,
        batch_size=8,
        pad_static_batch=True,
    )
    assert calls == [8]
    assert len(out) == 3
    assert out == ["res_0", "res_1", "res_2"]

    # Verificar lectura automática de cabecera JSON de Ultralytics `.engine`
    fake_eng = tmp_path / "modelBall.engine"
    hdr = json.dumps({"batch": 16, "imgsz": [736, 1280], "task": "detect"}).encode("utf-8")
    fake_eng.write_bytes(len(hdr).to_bytes(4, "little") + hdr + b"\x00\x01\x02")
    meta = _read_engine_metadata(str(fake_eng))
    assert meta["batch"] == 16
    assert parse_imgsz(meta["imgsz"]) == (736, 1280)


def test_shared_gpu_letterbox_exact_equivalence() -> None:
    frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(2)]
    # Píxel BGR puro rojo (0, 0, 255) en el centro para verificar BGR -> RGB
    frames[0][540, 960] = (0, 0, 255)

    out = build_shared_gpu_tensors(frames, [(736, 1280)], device="cpu")
    tensor, meta = out[(736, 1280)]
    assert tuple(tensor.shape) == (2, 3, 736, 1280)
    assert meta.pad_left == 0 and meta.pad_right == 0
    assert meta.pad_top == 8 and meta.pad_bottom == 8
    assert meta.gain == pytest.approx(1280.0 / 1920.0)
    # Padding superior debe ser exactamente 114/255
    assert float(tensor[0, 0, 0, 0]) == pytest.approx(114.0 / 255.0, abs=1e-4)

    # Round-trip de cajas y keypoints (espacio letterbox -> 1920x1080)
    orig_box = np.array([[300.0, 150.0, 600.0, 450.0]], dtype=np.float32)
    net_box = np.array([
        [
            orig_box[0, 0] * meta.gain + meta.pad_left,
            orig_box[0, 1] * meta.gain + meta.pad_top,
            orig_box[0, 2] * meta.gain + meta.pad_left,
            orig_box[0, 3] * meta.gain + meta.pad_top,
        ]
    ], dtype=np.float32)
    np.testing.assert_allclose(unscale_boxes_xyxy(net_box, meta), orig_box, atol=1e-3)

    orig_kpt = np.array([[960.0, 540.0], [0.0, 0.0]], dtype=np.float32)
    net_kpt = np.array([[960.0 * meta.gain + meta.pad_left, 540.0 * meta.gain + meta.pad_top], [0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(unscale_keypoints_xy(net_kpt, meta), orig_kpt, atol=1e-3)


def test_fast_pass2_postprocess_algorithms() -> None:
    from ball.postprocess import Detection as BallDet, _select_global_chain
    from player.postprocess import PlayerDetection, _filter_and_stitch_tracklets, _suppress_overlapping_tracks

    # Ball DP O(T log T): debe enlazar tracklets cercanos y saltar huecos grandes (> max_interp_gap)
    t1 = [BallDet(frame=f, class_id=0, confidence=0.8, cx=100.0 + f, cy=200.0, width=10.0, height=10.0) for f in range(0, 10)]
    t2 = [BallDet(frame=f, class_id=0, confidence=0.8, cx=100.0 + f, cy=200.0, width=10.0, height=10.0) for f in range(15, 25)]
    t3 = [BallDet(frame=f, class_id=0, confidence=0.8, cx=500.0 + (f - 200), cy=300.0, width=10.0, height=10.0) for f in range(200, 220)]
    chain = _select_global_chain([t1, t2, t3], {"max_interp_gap": 75, "base_gate_px": 25.0, "max_speed_px": 25.0})
    assert len(chain) == 3

    # Player stitching O(T*k) + overlap suppression O(T*k)
    p1 = [PlayerDetection(frame=f, class_id=2, confidence=0.9, cx=200.0 + f, cy=400.0, width=30.0, height=70.0) for f in range(0, 15)]
    p2 = [PlayerDetection(frame=f, class_id=2, confidence=0.9, cx=200.0 + f, cy=400.0, width=30.0, height=70.0) for f in range(20, 35)]
    stitched, _, _ = _filter_and_stitch_tracklets([p1, p2], {"min_track_frames": 3, "max_stitch_gap": 35})
    assert len(stitched) == 1 and len(stitched[0]) == 30

    dup = [PlayerDetection(frame=f, class_id=2, confidence=0.8, cx=202.0 + f, cy=401.0, width=30.0, height=70.0) for f in range(5, 15)]
    kept, removed = _suppress_overlapping_tracks([stitched[0], dup], nms_dist_px=20.0, nms_iou_thresh=0.7)
    assert len(kept) == 1 and removed == 1
