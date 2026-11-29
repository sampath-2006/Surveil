# Surveil

**Edge surveillance and hazard-analysis prototype with a 3D mapping scaffold**

[![Target profile](https://img.shields.io/badge/target-Raspberry%20Pi%205%20%7C%2016%20GB-C51A4A)](config/rpi5_16gb.yaml)
[![Backend](https://img.shields.io/badge/backend-Python%20%7C%20Flask-3776AB)](src/main.py)
[![Dashboard](https://img.shields.io/badge/dashboard-React%2019%20%7C%20Vite-61DAFB)](frontend/package.json)
[![Project status](https://img.shields.io/badge/status-research%20prototype-orange)](#current-implementation-status)

Surveil combines a camera-processing loop, a lightweight image trigger, Moondream-based hazard descriptions, alerting hooks, a Flask API, and a React dashboard. The repository also contains a prototype 3D-map writer that saves PLY point clouds and metadata.

> **Scope:** this is a research prototype. The current map writer produces fixed synthetic geometry rather than reconstructing a measured room. Camera capture falls back to a generated frame when no camera is available. See [Current implementation status](#current-implementation-status) before interpreting screenshots or map files as real-world results.

## Contents

- [What the project does](#what-the-project-does)
- [Fine-tuning validation results](#fine-tuning-validation-results)
- [Architecture](#architecture)
- [3D maps and PLY files](#3d-maps-and-ply-files)
- [Current implementation status](#current-implementation-status)
- [Setup](#setup)
- [Run the backend and dashboard](#run-the-backend-and-dashboard)
- [API routes](#api-routes)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)

## What the project does

1. **Capture and filter frames.** The backend reads a camera frame, selects changed keyframes using SSIM, and runs the MobileNetV3 ONNX trigger with a temporal filter.
2. **Describe suspected hazards.** Triggered frames are passed to Moondream through llama.cpp. The analyzer asks for structured fields: hazard type, location, severity, and recommended action.
3. **Raise alerts.** High and critical results can be sent through the alert manager and MQTT integration.
4. **Serve the dashboard.** Flask exposes system state, camera frames, danger controls, and map endpoints. The React/Vite UI polls the API and displays those results.
5. **Generate a map scaffold.** A scheduled or manual mapping cycle calls object-detection and depth-estimation wrappers and writes versioned PLY, JSON, and PNG files. The current PLY geometry and PNG views are synthetic placeholders.

The target hardware profile is a Raspberry Pi 5 with 16 GB RAM, configured in `config/rpi5_16gb.yaml`. Performance on that target has not been established by the validation numbers below.

## Fine-tuning validation results

The final values below are from the supplied training-log screenshot. The screenshot shows two epochs with 900/900 updates each and training loss falling from 0.4980 to 0.0333.

| Final validation metric | Result | Interpretation |
|---|---:|---|
| Valid JSON | **100%** | All evaluated outputs were parseable JSON with the required fields. |
| Hazard-type accuracy | **84%** | The predicted hazard type matched the validation label on 84% of examples. |
| Severity accuracy | **84%** | The predicted severity matched the validation label on 84% of examples. |
| Exact structured match | **64.67%** | Every required output field matched the reference on 64.67% of examples. |

The screenshot does not show the validation-set size or sampling procedure. Treat these as the reported validation results for that run, not as a guarantee of performance on unseen cameras or in production.

The project also has a separate 30-image external test of the local GGUF model pair: 36.7% accuracy, 23.2% macro F1, 100% exact one-word output, and 14.77 seconds mean inference latency on a Windows CPU. That test used a different dataset and response format; it is **not** the fine-tuning validation above. Its saved results are in `data/external_test/deepquest_test_sample_results.json`.

The training screenshot says a merged Hugging Face checkpoint was saved to Google Drive. The local backend is configured with `models/moondream2-q4_k_m.gguf` and `models/moondream2-mmproj-f16.gguf`; the screenshot does not verify that the local text GGUF contains the merged fine-tuned weights. The projector is a vision component paired with a text model, not a standalone replacement for the text weights.

## Architecture

```mermaid
flowchart LR
    CAM[Camera or generated fallback] --> FE[FrameEngine]
    FE --> KF[SSIM keyframe selector]
    FE --> CURRENT[Latest frame]
    KF --> TR[MobileNetV3 ONNX trigger]
    TR -->|suspected event| VLM[Moondream image analysis]
    CURRENT --> VLM
    VLM --> JSON[Structured hazard JSON]
    JSON --> ALERT[AlertManager / MQTT]

    KF --> BUFFER[Recent keyframe buffer]
    BUFFER --> MAPLOOP[Scheduled or manual mapping cycle]
    MAPLOOP --> DET[Object detector wrapper]
    MAPLOOP --> DEPTH[Depth estimator]
    DET -. invoked; output is not fused .-> RECON[MapReconstructor]
    DEPTH -. invoked; output is not fused .-> RECON
    RECON --> PLY[PLY point cloud + JSON metadata]
    RECON --> PNG[Synthetic PNG snapshots]
    PLY --> API[Flask API :5000]
    PNG --> API
    CURRENT --> API
    API --> UI[React / Vite dashboard :5173]
```

`src/main.py` starts the capture/surveillance, danger-analysis, mapping, Flask API, and data-pruning workers. The frame engine uses camera index 0; if it cannot open a source, it generates a synthetic room frame. The configured mapping interval is 300 seconds, with up to three recent keyframes per cycle; mapping can also be triggered through the API.

### Main model components

| Component | Configured role | Current state |
|---|---|---|
| MobileNetV3 INT8 ONNX | Fast candidate trigger | Runs through ONNX Runtime with temporal filtering. |
| Moondream text GGUF + mmproj GGUF | Image-based hazard analysis and JSON output | Loaded by the backend through llama.cpp and `MoondreamChatHandler`. Local text weights are not confirmed to be the merged fine-tuned checkpoint. |
| Florence-2 ONNX wrapper | Object boxes for map annotations | The wrapper currently returns placeholder detections instead of running the full Florence preprocessing and decoding pipeline. |
| Depth estimator | Per-pixel depth for mapping | The configured file is a GGUF while the estimator expects ONNX; current code falls back to a geometric depth approximation. |

## 3D maps and PLY files

PLY (Polygon File Format, also called Stanford PLY) can store either a point cloud or a mesh. Surveil currently writes an ASCII **point cloud**: each vertex row contains `x y z red green blue`. The current map has 4,800 vertices and no face records, so it is not a polygon mesh.

The current writer creates fixed example geometry:

| Point group | Count | How it is generated |
|---|---:|---|
| Floor | 1,000 | Fixed grid on the floor plane |
| Back wall | 800 | Fixed grid on the wall plane |
| Desk-shaped block | 3,000 | Fixed cuboid-like grid |
| **Total** | **4,800** | Vertices written to the PLY file |

The coordinates and object metadata are prototype values. `MapReconstructor.rebuild_map` does not use its keyframes, detections, or depth-map arguments to construct the PLY. The PNG snapshots are also generated from fixed drawing instructions; they are not projections of the PLY vertices. Opening the file successfully in CloudCompare, MeshLab, or Blender confirms that it is readable, not that the room geometry is accurate.

A real reconstruction would need compatible depth inference, camera intrinsics, camera poses, pixel back-projection, multi-frame alignment and fusion, and a renderer that projects the fused geometry. See the [final architecture and 3D mapping report](docs/Final_Surveil_Project_Report.pdf) for the detailed explanation and example PLY header.

## Current implementation status

| Area | Status |
|---|---|
| Camera feed | Real camera capture is attempted; a generated frame is used if a camera is unavailable. |
| Hazard trigger and VLM | Implemented as a prototype pipeline; the final fine-tuning validation metrics are listed above. |
| Alerts | MQTT dispatch is integrated, but delivery depends on a reachable broker and has not been verified in the latest local run. |
| Object detection and depth | Model wrappers exist, but the current configuration/runtime has placeholder or fallback behavior. |
| 3D mapping | PLY, metadata, and snapshot outputs exist; the geometry and views are synthetic. |
| Raspberry Pi deployment | A Pi 5 / 16 GB profile exists; the reported external test ran on a Windows CPU, not the Pi. |

## Setup

### Prerequisites

- Python 3.10 or newer. `llama-cpp-python` may need a platform-specific wheel or native build tools.
- Node.js 20.19+ or 22.12+ and npm for the frontend (required by the repository's [Vite 8 setup](https://vite.dev/guide/)).
- A camera connected to the machine running the backend if you want a camera feed rather than the generated fallback.
- Model files placed under `models/`; large model weights are intentionally excluded from Git.

### Install dependencies

Run these commands from the repository root. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt Flask flask-cors
```

Install the frontend packages:

```powershell
cd frontend
npm ci
cd ..
```

The API uses Flask and Flask-CORS in addition to the packages listed in `requirements.txt`.

### Model files

The default profile refers to model paths under `models/`, including:

- `mobilenetv3_small_int8.onnx`
- `moondream2-q4_k_m.gguf`
- `moondream2-mmproj-f16.gguf`
- `florence2_large_int8.onnx`
- `depthvlm-4b-q4_k_m.gguf` (the current depth estimator expects an ONNX model instead)

Obtain weights from sources you are authorized to use and confirm that each file matches the configured model format. Do not commit model weights or private access tokens.

## Run the backend and dashboard

Start the backend from the repository root:

```powershell
python src/main.py
```

The Flask API listens on `http://127.0.0.1:5000`.

In a second terminal, start the frontend:

```powershell
cd frontend
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The frontend currently calls the backend at `http://127.0.0.1:5000/api`.

The development API key is `dev_secret_key`. The frontend currently sends this value directly, and the backend uses it as its default. Keep the application on a trusted local network; change the frontend and backend key handling before exposing it to other users.

## API routes

Protected routes expect the `X-API-Key` header.

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/state` | Runtime state and active-model information |
| GET | `/api/feed` | MJPEG stream |
| GET | `/api/current_frame` | Latest frame snapshot |
| GET | `/api/map_info` | Current map metadata |
| GET | `/api/map_snapshot?view={name}` | A saved map snapshot |
| POST | `/api/render_map_view` | Request a map-view render |
| POST | `/api/trigger_danger` | Manually trigger danger analysis |
| POST | `/api/trigger_mapping` | Request a mapping cycle |

## Repository layout

```text
config/                 Runtime and Raspberry Pi profile
data/                   Evaluation summaries; generated maps and datasets are local/ignored
docs/                  Architecture, evaluation, and project reports
frontend/              React dashboard and Vite configuration
models/                 Local ONNX/GGUF model weights (ignored by Git)
notebooks/              Fine-tuning workflow
reports/                Evaluation and implementation notes
scripts/                Download, benchmark, and evaluation utilities
src/                    Capture, detection, mapping, API, and runtime code
tests/                  Project tests
```

## Documentation

- [Final project report (PDF)](docs/Final_Surveil_Project_Report.pdf) - model and runtime architecture, supplied final metrics, file structure, and detailed 3D-map explanation.
- [Editable final report (Markdown)](docs/Final_Surveil_Project_Report.md)
- [Documentation index](docs/README.md)
- [Model improvement notes](model_improvements.md)
- [Evaluation and implementation analysis](reports/accuracy_fixes.md)

## Data and Git

The repository ignore rules exclude local model weights, acquired datasets, training-image bundles, generated maps, caches, and temporary renders. Small evaluation summaries and the documentation are kept separate so they can be reviewed without committing large local datasets.
