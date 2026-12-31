# Scouting Inference (`scouting-inference`)

Pipeline productivo y modular de Computer Vision para análisis táctico de partidos de fútbol: **detección/tracking de balón**, **detección/tracking y clasificación de equipos de jugadores**, **calibración/homografía PTZ estabilizada (FIFA 105×68m)**, **proyección táctica 2D** y **detección de eventos (pases, intercepciones y remates)**.

Soporta ejecución con perfiles YAML heredados (`configs/base.yaml`) para **OpenVINO**, **PyTorch (`.pt`)** y **TensorRT (`.engine`)**.

## Estructura del proyecto

```text
app/
├── pyproject.toml           # Metadatos productivos y configuración de pytest
├── requirements.txt         # Dependencias runtime
├── run_pipeline.py          # Punto de entrada único (ball | player | homography | events | all)
├── configs/
│   ├── base.yaml            # Hiperparámetros compartidos
│   ├── engine.yaml          # Perfil TensorRT (.engine)
│   ├── pt.yaml              # Perfil PyTorch (.pt)
│   └── openvino.yaml        # Perfil Intel OpenVINO (CPU / iGPU / NPU)
├── common/
│   ├── config_loader.py     # Carga YAML con herencia `extends` + overrides CLI
│   └── video_reader.py      # ThreadedOpenCVReader compartido
├── ball/
│   ├── infer.py             # Inferencia YOLO balón -> detections_raw.csv
│   └── postprocess.py       # Kalman + ByteTrack + Viterbi DP + PCHIP -> detections_clean.csv
├── player/
│   ├── infer.py             # Inferencia YOLO jugadores -> detections_player.csv
│   ├── postprocess.py       # Kalman + Hungarian + stitching + PCHIP -> detections_player_clean.csv
│   └── team_classifier.py   # Clasificación CIELAB + K-Means (desde samples o video)
├── homography/
│   ├── config.py            # Configuración tipada PTZ / ShotCut / LineRefinement / Temporal
│   ├── infer.py             # Inferencia PTZ streaming (sin OOM) y modo legacy RANSAC
│   ├── ptz_model.py         # Modelo proyectivo PTZ 3/4 DoF + calibración global de estadio
│   ├── ptz_pipeline.py      # Orquestador PTZ + LK + Distance Transform
│   ├── temporal_ptz.py      # MaskedLKTracker + suavizado Savitzky-Golay / RTS
│   ├── line_refinement.py   # Refinamiento híbrido por líneas blancas
│   ├── shot_cut.py          # Segmentación de tomas por firmas ligeras
│   ├── geometry.py          # ViewTransformer y doble pasada RANSAC
│   ├── stabilizer.py        # OpticalFlowEMAStabilizer (modo legacy)
│   ├── visualizer.py        # Renderizado de cancha y vista expandida
│   └── pipeline.py          # CLI standalone de homografía
├── combined/
│   ├── pipeline.py          # Orquestador combinado 2D (`--task all`)
│   ├── io.py                # Carga/exportación de CSVs
│   ├── json_exporter.py     # Exportador de `tracking_output.json` y `match_metadata.json` (contrato Frontend 2D)
│   ├── aerial_physics.py    # Detección y proyección al suelo de parábolas aéreas
│   ├── smoothing.py         # Suavizado 2D Savitzky-Golay de jugadores
│   └── renderer.py          # Panel táctico 2D y anotación broadcast
├── events/
│   ├── pipeline.py          # Orquestador de eventos en memoria y standalone (`--task events`)
│   ├── camera_context.py    # Contexto geométrico H(t), cortes e inferencia de ataque/porteros
│   ├── touch_detector.py    # Cinemática compensada por cámara y detección de toques
│   ├── possession_fsm.py    # Máquina de estados de posesión y vuelos
│   ├── event_classifier.py  # Clasificador de pases, intercepciones y remates
│   └── feature_exporter.py  # Exportador de ventanas ML (±R frames)
└── tests/                   # Suite de tests unitarios y de regresión CV
```

## Uso rápido

```bash
pip install -r requirements.txt

# Pipeline completo 2D + eventos (TensorRT)
python run_pipeline.py --task all --config configs/engine.yaml --video /content/partido.mp4

# Mismo proceso omitiendo generación de videos (solo resultados de inferencia CSV/JSON/NPZ)
python run_pipeline.py --task all --config configs/engine.yaml --video /content/partido.mp4 --no-video

# Solo homografía PTZ estabilizada
python run_pipeline.py --task homography --config configs/pt.yaml --video ruta/video.mp4 --model ruta/modelo.pt --frame-stride 3

# Detección offline de eventos (sin re-ejecutar YOLO)
python run_pipeline.py --task events --config configs/engine.yaml --output-dir outputs/engine

# Ejecutar tests
pytest -v
```
