from pathlib import Path
from typing import Any
import yaml


def parse_imgsz(val: Any, default: int = 1280) -> int | tuple[int, int]:
    """Normaliza `imgsz` como entero cuadrado (1280) o tupla rectangular (H, W) ej. (736, 1280)."""
    if val is None:
        return default
    if isinstance(val, (list, tuple)):
        if len(val) == 1:
            return int(val[0])
        if len(val) >= 2:
            return (int(val[0]), int(val[1]))
        return default
    if isinstance(val, str):
        parts = [p.strip() for p in val.replace("x", ",").split(",") if p.strip()]
        if len(parts) == 1:
            return int(parts[0])
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1]))
        return default
    return int(val)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Combina recursivamente dos diccionarios sin mutar el diccionario base."""
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_yaml_with_extends(config_path: Path) -> dict[str, Any]:
    with open(config_path, mode="r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    extends = cfg.pop("extends", None)
    if extends:
        base_path = (config_path.parent / str(extends)).resolve()
        base_cfg = _load_yaml_with_extends(base_path)
        return _deep_merge(base_cfg, cfg)
    return cfg


def load_config(
    config_path: str,
    task: str,
    video_override: str | None = None,
    model_override: str | None = None,
    output_dir_override: str | None = None,
    max_frames_override: int | None = None,
    device_override: str | None = None,
    frame_stride_override: int | None = None,
    ball_model_override: str | None = None,
    player_model_override: str | None = None,
    homography_model_override: str | None = None,
    no_video: bool = False,
    batch_size_override: int | None = None,
    homo_stride_override: int | None = None,
) -> dict[str, Any]:
    """Carga un YAML de configuración (con herencia `extends`) y aplica overrides recibidos por CLI."""
    cfg = _load_yaml_with_extends(Path(config_path))

    if video_override is not None:
        cfg["video"] = video_override

    models = cfg.setdefault("models", {})
    if model_override is not None and task != "all":
        models[task] = model_override
    if ball_model_override is not None:
        models["ball"] = ball_model_override
    if player_model_override is not None:
        models["player"] = player_model_override
    if homography_model_override is not None:
        models["homography"] = homography_model_override
    cfg["model"] = models.get(task)

    if task == "all":
        missing = [t for t in ("ball", "player", "homography") if not models.get(t)]
        if missing:
            raise ValueError(f"Para task='all' faltan rutas de modelo en YAML para: {missing}")
    elif task != "events" and not cfg.get("model"):
        raise ValueError(f"No se definió ruta de modelo para la tarea '{task}' ni se pasó --model.")

    base_out = Path(output_dir_override or cfg.get("output_dir", "outputs"))
    cfg["base_output_dir"] = str(base_out)
    task_out = base_out / task
    task_out.mkdir(parents=True, exist_ok=True)
    cfg["task_output_dir"] = str(task_out)

    videos_out = Path(cfg.get("videos_dir", "outputs/videos"))
    videos_out.mkdir(parents=True, exist_ok=True)
    cfg["videos_output_dir"] = str(videos_out)

    inf = cfg.setdefault("inference", {})
    if max_frames_override is not None:
        inf["max_frames"] = None if max_frames_override < 0 else max_frames_override
    if frame_stride_override is not None:
        stride_val = max(1, frame_stride_override)
        inf["frame_stride"] = stride_val
        if task == "homography":
            cfg.setdefault("homography", {})["yolo_stride"] = stride_val
    if device_override is not None:
        cfg["device"] = int(device_override) if device_override.isdigit() else device_override
    if batch_size_override is not None:
        inf["batch_size"] = max(1, int(batch_size_override))
    if homo_stride_override is not None:
        cfg.setdefault("homography", {})["yolo_stride"] = max(1, int(homo_stride_override))

    if no_video:
        inf["write_raw_video"] = False
        cfg.setdefault("ball", {}).setdefault("postprocess", {})["render_video"] = False
        cfg.setdefault("player", {}).setdefault("postprocess", {})["render_video"] = False
        homo_cfg = cfg.setdefault("homography", {})
        homo_cfg["write_video"] = False
        homo_dbg = homo_cfg.setdefault("debug", {})
        homo_dbg["export_comparison_video"] = False
        homo_dbg["export_expanded_video"] = False
        cfg.setdefault("combined", {})["render_video"] = False
        cfg.setdefault("events", {})["export_debug_video"] = False

    return cfg
