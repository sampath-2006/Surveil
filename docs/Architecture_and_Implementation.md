# Architecture and Implementation Status

**Status snapshot: 27 November 2026**

This note describes the checked-in runtime path and separates it from planned or partially implemented modules.

## Runtime flow

`src/main.py` starts five daemon threads: data pruning, Flask API, surveillance capture, danger analysis, and scheduled mapping. The main surveillance loop owns `FrameEngine` and `DangerTrigger`. The mapping loop uses up to three keyframes collected by the surveillance loop and runs every 300 seconds by default.

### Capture and trigger

`FrameEngine` opens camera 0 at the configured 640 by 480 resolution and 30 FPS. If capture is unavailable, it generates a synthetic room frame with overlays and ambient noise. `KeyframeSelector` reduces each frame to grayscale and compares it with the most recent keyframe using SSIM. The trigger only runs on selected keyframes.

`DangerTrigger` loads a MobileNetV3 ONNX model and preprocesses frames to 224 by 224. It then applies the `TemporalVotingFilter`. The current configuration is a window of five positive/negative results with a two-hit threshold. When the ONNX file is absent, the fallback assigns random scores for simulation.

### Contextual hazard analysis

After a trigger, the danger thread analyzes the latest shared frame through `VLMDangerAnalyzer`. The wrapper requests Moondream from `VLMManager`, encodes the frame as JPEG, and uses a JSON schema grammar when the installed `llama.cpp` binding supports it. It fills missing response fields with defaults. Only HIGH and CRITICAL results are dispatched through `AlertManager` to MQTT.

If Moondream cannot be loaded, the mock path returns a fixed FIRE/HIGH result after a delay. This path is useful for exercising the alert plumbing, but it is not model inference.

### Mapping and output

The mapping thread calls the Florence wrapper, `VLMDepthEstimator`, and the global `MapReconstructor`. The configured mapping interval is 300 seconds, with three keyframes per cycle.

Current implementation boundary:

- `VLMObjectDetector` does not currently call `InferenceSession.run`; its non-mock branch appends a fixed placeholder object result.
- The config path points to `depthvlm-4b-q4_k_m.gguf`. `VLMDepthEstimator` instead attempts to load an ONNX Runtime session, so the configured GGUF path falls back to its hand-built geometric depth map.
- `MapReconstructor.rebuild_map` increments the map version and writes a fixed room point cloud and fixed desk/doorway metadata. The `keyframes`, `detections`, and `depth_maps` parameters are not used to construct the output.
- `render_novel_view` draws a stylized grid, wireframe objects, random points, and labels. It does not perform a camera projection of the generated point cloud.

### Improvements modules

| Module | Present in repository | Called from `src/main.py` |
| --- | --- | --- |
| Temporal voting | Yes | Yes, through `DangerTrigger` |
| SAHI slice generator and NMS | Yes | No |
| Cascade candidate verification | Yes | No |
| Per-class thresholds | Yes | No |

The configuration contains settings for cascaded verification, SAHI, and class thresholds, but the main loop does not connect those settings to the respective modules.

## API and dashboard

The Flask service exposes state, video, current-frame, map metadata, map snapshots, on-demand rendering, and manual trigger endpoints. The React dashboard polls state once per second and provides buttons to trigger danger analysis, mapping, and map-view rendering.

`/api/state` and control endpoints use the API-key decorator. `/api/feed`, `/api/current_frame`, and `/api/map_snapshot` check a supplied token but permit requests where no token is provided. The default development key is embedded in the frontend; replace this arrangement before any public or shared-network deployment.

## Maintenance and hardware controls

`ThermalMonitor` is consulted by the surveillance and mapping loops. The data-pruning thread deletes old files under map and log directories. The repository also includes a systemd service file. These mechanisms are scaffolding and should be verified on the Raspberry Pi deployment target before being described as production-tested.

## Source files

- [Runtime thread setup](../src/main.py)
- [Frame capture and keyframe selection](../src/capture/frame_engine.py) and [SSIM selector](../src/capture/keyframe_selector.py)
- [Trigger and temporal vote filter](../src/detection/trigger.py) and [temporal filter](../src/detection/temporal_filter.py)
- [Moondream analyzer](../src/detection/vlm_danger.py) and [model manager](../src/optimization/vlm_manager.py)
- [Mapping detector](../src/mapping/vlm_object_detector.py), [depth estimator](../src/mapping/vlm_depth_estimator.py), and [reconstructor](../src/mapping/reconstructor.py)
- [Flask API](../src/api.py) and [dashboard](../frontend/src/App.jsx)

