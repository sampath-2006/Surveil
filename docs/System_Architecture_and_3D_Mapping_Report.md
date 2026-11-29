# Surveil System Architecture and 3D Mapping Report

**Project:** Surveil — edge surveillance, hazard analysis, and 3D mapping prototype  
**Status snapshot:** 29 November 2026  
**Configuration profile:** Raspberry Pi 5, 16 GB RAM (`config/rpi5_16gb.yaml`)

## Executive summary

Surveil is organized as two related pipelines. The surveillance pipeline watches video frames, uses a small image classifier to decide when a frame needs deeper analysis, and asks Moondream to produce a structured hazard assessment. The mapping pipeline periodically collects keyframes, requests object detections and depth estimates, and writes map files for the dashboard.

The software structure and data formats are present, but the current 3D map output is a **synthetic prototype point cloud**. The map writer does not yet fuse camera frames, detections, or depth maps into real room geometry. The current local model pairing is a Q4_K_M Moondream text GGUF plus the uploaded F16 multimodal projector GGUF. The projector file is a component paired with the text model, not a standalone model.

The user reports that fine-tuning completed successfully. The workspace contains the uploaded projector and the existing Q4_K_M text model, and the backend has loaded that pair for inference. The training run ID and provider-side validation report are not present in this workspace; the external image test below is a separate local evaluation, not a training validation score.

## 1. System architecture

~~~mermaid
flowchart LR
    CAM[Camera or video source] --> FE[FrameEngine]
    FE --> KF[SSIM keyframe selector]
    FE --> SH[Shared latest frame]
    KF --> TR[MobileNetV3 INT8 ONNX trigger]
    TR -->|suspected event| DA[Moondream danger analysis]
    SH --> DA
    DA -->|JSON hazard result| AL[AlertManager / MQTT]
    KF --> KB[Recent keyframe buffer]
    KB -->|scheduled or manual mapping| OD[Florence object detection wrapper]
    KB --> DP[Depth estimator]
    OD --> MR[MapReconstructor]
    DP --> MR
    MR --> PLY[map_vN.ply + metadata JSON]
    MR --> PNG[2D map snapshot PNGs]
    PLY --> API[Flask API :5000]
    PNG --> API
    SH --> API
    API --> UI[React / Vite dashboard :5173]
~~~

At runtime, `src/main.py` starts independent threads for surveillance, danger analysis, scheduled mapping, the Flask API, and data pruning. The threads share the most recent camera frame, a small rolling keyframe buffer, and danger/mapping state.

### Surveillance and hazard pipeline

1. `FrameEngine` reads camera index 0 at the configured resolution and frame rate. If it cannot open a source, it generates a synthetic room frame. On the Windows host used for the latest local run, no camera device was available, so the dashboard showed this fallback.
2. `KeyframeSelector` compares resized grayscale frames using SSIM. With the configured threshold of 0.92, a sufficiently changed frame is stored as a keyframe.
3. `DangerTrigger` preprocesses a frame to 224×224 and runs the MobileNetV3 ONNX model. The temporal filter can require two detections within a five-frame window before signaling an event.
4. The danger-analysis thread loads Moondream only when an event arrives. The current configuration supplies both the text model and the F16 projector. `MoondreamChatHandler` handles the image input, while a JSON grammar constrains output to the expected hazard fields.
5. HIGH or CRITICAL results are passed to `AlertManager`, which can dispatch through MQTT. The MQTT broker was not available during the last local run, so successful alert delivery was not verified.

### Mapping pipeline: intended flow

The mapping loop runs at the configured interval (300 seconds) or after a manual mapping request. It keeps up to three recent keyframes, then calls the object-detection wrapper, depth estimator, and `MapReconstructor`.

A real depth-based point cloud normally works like this:

1. Estimate a depth value Z for image pixels.
2. Use camera calibration (focal lengths and optical center) to back-project each pixel into 3D. The project includes the standard pinhole equations in `VLMDepthEstimator.backproject_to_3d`:

   - X = (u − cx) × Z / fx
   - Y = (v − cy) × Z / fy
   - Z = depth at pixel (u, v)

3. Transform points from each camera frame into a shared world coordinate system using camera poses.
4. Filter and fuse overlapping points from multiple frames; associate detections with 3D regions.
5. Save the resulting geometry and metadata, then render views from that geometry.

The back-projection helper exists, but the current `MapReconstructor.rebuild_map` does not call it. It also does not use its `keyframes`, `detections`, or `depth_maps` arguments to produce the saved PLY geometry. The current output should therefore be described as a simulated map scaffold, not a measured reconstruction of a real room.

## 2. Model components

| Role | Configured files / runtime | What it is meant to do | Current implementation status |
|---|---|---|---|
| Fast event trigger | `models/mobilenetv3_small_int8.onnx` | Lightweight frame-level suspect/safe gate before expensive VLM analysis. | Loaded through ONNX Runtime; temporal voting can suppress one-frame detections. |
| Contextual hazard analysis | `models/moondream2-q4_k_m.gguf` + `models/moondream2-mmproj-f16.gguf` | Read an image and return hazard type, location, severity, and action. | Backend is configured to load the text model with the uploaded multimodal projector through `MoondreamChatHandler` and llama.cpp. The local test confirmed that this pair loads and answers an image query. |
| Object detection for maps | `models/florence2_large_int8.onnx` | Find objects and image-space boxes for 3D map annotations. | The wrapper does not currently execute a complete Florence preprocessing/decoding pipeline; it returns placeholder detections. |
| Depth estimation for maps | Config points to `models/depthvlm-4b-q4_k_m.gguf`; `VLMDepthEstimator` expects an ONNX model. | Produce a depth map for each keyframe. | The configured GGUF is passed to ONNX Runtime and fails model parsing; the estimator then uses a hand-built geometric depth gradient. |

The two Moondream files serve different purposes: the Q4_K_M GGUF contains the text-model weights, and the mmproj GGUF supplies the vision side used to process images. The backend test used this pair; it did not establish that the local folder contains a complete merged fine-tuned text checkpoint or a separately saved adapter.

The latest saved external image sample evaluation is in `data/external_test/deepquest_test_sample_results.json`. It used 30 balanced images and this same local pair: accuracy 36.7%, macro F1 23.2%, exact one-word output 100%, and mean inference latency 14.77 seconds on the Windows CPU host. These are preliminary image-classification results, not end-to-end surveillance metrics or Raspberry Pi latency measurements.

## 3. 3D map files, explained

### What PLY means

PLY (Polygon File Format, also called Stanford PLY) is a container for 3D geometry. It can store a point cloud (vertices only) or a mesh (vertices plus faces that connect them). A PLY extension alone does not imply that a map came from a real camera or that it contains a mesh.

The current Surveil writer produces an **ASCII point cloud**. The header of `data/maps/map_v5.ply` declares:

~~~text
ply
format ascii 1.0
element vertex 4800
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
-3.5000 -1.8000 0.0000 45 55 65
~~~

After the header, each row is one point: X, Y, Z coordinates followed by red, green, and blue color values. For example, the final row above is one dark-colored point on the floor plane. The current file has no `element face` section, so it is a point cloud, not a connected polygon mesh.

### What the current map contains

The current generator creates 4,800 fixed points:

| Generated group | Construction in code | Point count |
|---|---|---:|
| Floor | 40 X positions × 25 Y positions at Z=0 | 1,000 |
| Back wall | 40 X positions × 20 Z positions at Y=1.8 | 800 |
| Desk-shaped block | 20 X × 15 Y × 10 Z positions | 3,000 |
| **Total** | Vertices written to the PLY | **4,800** |

The coordinates are generated from fixed numeric ranges in `MapReconstructor`; they are not computed from camera calibration or the depth estimator. The current example metadata reports room bounds of X −3.5 to 3.5 m, Y −1.8 to 1.8 m, and Z 0 to 3 m. These values are prototype coordinates, not validated physical measurements.

### Map outputs and where they go

~~~text
data/maps/
├── map_vN.ply                    # Point coordinates and per-point RGB color
├── map_vN_metadata.json          # Version, bounds, point count, object metadata
└── snapshots/
    ├── map_vN_isometric_projection.png
    ├── map_vN_perspective_center.png
    ├── map_vN_top_down_ortho.png
    └── latest_render.png
~~~

The metadata is a separate JSON file. In the current implementation, object labels such as “desk” and “doorway,” their boxes, and confidence values are fixed sample values; they are not derived from the map-generation arguments.

The PNG snapshots are also synthesized placeholders. `render_novel_view` draws a fixed grid, fixed desk and doorway boxes, and a set of seeded point marks directly onto a 2D canvas. It does not load the PLY and project its vertices into a camera view. Therefore, the PNGs are not visual renderings of the saved PLY geometry yet.

The files can be opened in point-cloud tools such as CloudCompare, MeshLab, or Blender. Seeing the file in a 3D viewer verifies that the PLY is readable; it does not verify the accuracy of the geometry.

## 4. Backend, API, and frontend

- **Backend entry point:** `python src/main.py`
- **Backend:** Flask API on port 5000, plus capture, danger, mapping, and pruning threads.
- **Frontend:** React application served by Vite on port 5173 during development.
- **Frontend API address:** currently hard-coded to `http://127.0.0.1:5000/api` in `frontend/src/App.jsx`.
- **Useful API routes:** `/api/state`, `/api/feed`, `/api/current_frame`, `/api/map_info`, `/api/map_snapshot`, `/api/trigger_danger`, `/api/trigger_mapping`, and `/api/render_map_view`.
- **Development key:** the backend/frontend currently use `dev_secret_key` by default. Replace it before exposing the service beyond a local development machine.

## 5. Project file structure

~~~text
Surveil/
├── config/
│   └── rpi5_16gb.yaml              # Hardware and model paths, thresholds, mapping interval
├── data/
│   ├── maps/                       # PLY maps, JSON metadata, PNG snapshots
│   ├── cctv_hazard_train/          # Fine-tuning dataset images and labels
│   ├── acquired_datasets/          # Downloaded external datasets
│   ├── external_test/              # Saved external model evaluation results
│   └── *.json                      # Benchmark and detector evaluation outputs
├── docs/                           # Reports and implementation notes
├── frontend/
│   └── src/                        # React dashboard and CSS
├── models/                         # ONNX and GGUF model components
├── notebooks/                      # Hosted Moondream fine-tuning workflow
├── reports/                        # Earlier research/evaluation reports
├── scripts/                        # Download, benchmark, evaluation, and export helpers
├── src/
│   ├── alerting/                   # Alert manager and MQTT backend
│   ├── capture/                    # Frame engine and keyframe selector
│   ├── core/                       # Config and data-pruning scheduler
│   ├── detection/                  # Trigger, VLM analysis, temporal/cascade filters
│   ├── mapping/                    # Object detection, depth estimation, PLY writer
│   ├── optimization/               # Model manager and thermal monitoring
│   ├── api.py                      # Flask routes
│   └── main.py                     # Starts runtime threads
├── tests/                          # Existing project tests
├── README.md                       # Setup and run instructions
├── model_improvements.md            # Planned/recorded model improvements
└── requirements.txt                 # Python dependencies
~~~

## 6. Main implementation files

| File | Responsibility |
|---|---|
| `src/main.py` | Starts surveillance, danger-analysis, mapping, API, and pruning threads. |
| `src/capture/frame_engine.py` | Reads frames; generates a synthetic room frame if no camera opens. |
| `src/capture/keyframe_selector.py` | Selects changed frames using SSIM. |
| `src/detection/trigger.py` | Runs the MobileNetV3 trigger and temporal voting. |
| `src/detection/vlm_danger.py` | Encodes a frame, invokes Moondream, applies JSON constraints, and returns hazard fields. |
| `src/optimization/vlm_manager.py` | Loads/unloads VLMs and attaches the Moondream mmproj handler. |
| `src/mapping/vlm_object_detector.py` | Florence-2 detection wrapper; currently contains placeholder outputs. |
| `src/mapping/vlm_depth_estimator.py` | Depth ONNX loader, geometric fallback, and a pinhole back-projection helper. |
| `src/mapping/reconstructor.py` | Writes versioned PLY/JSON files and synthesized PNG views. |
| `src/api.py` | State, feed, mapping, and danger endpoints. |
| `frontend/src/App.jsx` | Dashboard state, video feed, map panels, and API calls. |

## 7. Current limitations and next engineering steps

1. **Connect a real camera source.** The latest Windows run had no accessible camera device and showed generated frames. A USB/CSI camera must be available to the machine running the backend, or the application needs a configured network stream source.
2. **Run real depth inference.** Supply a compatible Depth-Anything ONNX model or update the estimator to load the intended GGUF model. Record camera intrinsics and metric-depth calibration.
3. **Run actual Florence inference.** Add its image processor, tokenizer, ONNX inputs, decoder, and result post-processing rather than returning placeholder boxes.
4. **Connect depth to geometry.** Back-project per-pixel depth, transform points using camera poses, fuse frames, and associate object detections with 3D coordinates.
5. **Make PLY from measured geometry.** Replace the fixed floor/wall/desk loops with fused point data. If a surface mesh is required, create vertices and faces and write an `element face` section.
6. **Render the actual PLY.** Generate snapshots from loaded PLY geometry instead of drawing fixed overlays and random points.
7. **Evaluate mapping quality.** Compare against a known scene or reference geometry using point-cloud distance/completeness metrics; do not use map file size or a successful PLY parse as accuracy measures.
8. **Use a held-out camera/video split.** The small external image test is a classifier prompt check, not a validation of real-time event detection or 3D reconstruction.

## Source references in this project

- [Runtime orchestration](../src/main.py)
- [Frame capture](../src/capture/frame_engine.py)
- [Keyframe selection](../src/capture/keyframe_selector.py)
- [Hazard trigger](../src/detection/trigger.py)
- [Moondream analyzer](../src/detection/vlm_danger.py)
- [Model manager](../src/optimization/vlm_manager.py)
- [Map reconstructor](../src/mapping/reconstructor.py)
- [Object detector wrapper](../src/mapping/vlm_object_detector.py)
- [Depth estimator and back-projection helper](../src/mapping/vlm_depth_estimator.py)
- [Runtime configuration](../config/rpi5_16gb.yaml)
- [External 30-image sample metrics](../data/external_test/deepquest_test_sample_results.json)
