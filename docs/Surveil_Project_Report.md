# Surveil Edge Surveillance and 3D Mapping Project Report

**Technical project report**  
**Status snapshot:** 27 November 2026  
**Target platform:** Raspberry Pi 5 with 16 GB RAM

> **Model status:** Surveil currently uses the pretrained Moondream 2B Q4_K_M model. No task-specific Moondream fine-tune has been validated or deployed. Results in this report are separated into saved measurements, simulations, and projected outcomes.

## Executive summary

Surveil is a prototype for edge-based CCTV hazard analysis and room mapping. Its intended design uses a lightweight image classifier to screen selected camera frames, a vision-language model (VLM) to describe suspected hazards, and a separate mapping cycle to produce spatial artifacts. A Flask API connects the Python runtime to a React dashboard, while an MQTT backend can publish high-severity alerts.

The repository contains a functioning software scaffold, model-loading paths, a dashboard, evaluation scripts, and stored experiment results. The current Moondream model is pretrained; domain adaptation has not been completed. Several mapping and detection components still return fixed or synthetic outputs. The stored figures are therefore best presented as prototype component results and exploratory dataset experiments, not as validated end-to-end surveillance performance on a Raspberry Pi installation.

## 1. Project objective and scope

The project explores whether a constrained edge computer can combine continuous camera capture with selective hazard analysis. The design aims to reduce unnecessary VLM calls by using motion-based keyframe selection and a small trigger model. It also explores structured hazard reports, alert dispatch, and a basic 3D map interface.

The configured hazard vocabulary includes safe scenes, smoke, fire, conflict, intrusion, and other danger. The contextual analyzer is expected to return a JSON object containing hazard type, location, severity, and recommended action. The mapping path is intended to combine object detections and depth estimates into a Stanford PLY point cloud with metadata and rendered views.

## 2. System architecture

| Stage | Current component | Role |
| --- | --- | --- |
| Camera and frame selection | OpenCV `FrameEngine` and SSIM keyframe selector | Reads a camera at a configured 640 by 480 resolution and 30 FPS, then forwards frames that differ sufficiently from the last selected keyframe. A synthetic video frame is used when camera capture is unavailable. |
| Fast hazard trigger | MobileNetV3 Small INT8 ONNX and temporal voting | Scores selected frames and applies a configured 2-of-5 voting window before raising a danger event. If the trigger model cannot be loaded, the code uses a randomized mock trigger. |
| Contextual analysis | Pretrained Moondream 2B GGUF through `llama.cpp` | Analyzes the latest frame after a trigger and requests a constrained JSON response. High or critical severity results are sent to the alert manager. |
| Room mapping | Florence-2 wrapper, depth estimator, and map reconstructor | Runs on a five-minute schedule using up to three buffered keyframes. Current object detection and reconstruction remain partly synthetic; details are in the implementation notes. |
| API and dashboard | Flask REST API and React/Vite UI | Displays camera and map views, polls status, and provides manual danger and mapping triggers. |
| Alerts and maintenance | MQTT backend, thermal monitor, data pruner | Publishes high-severity alerts to MQTT, checks thermal state, and removes old map and log files on a daily schedule. |

The intended flow is:

```text
Camera -> SSIM keyframe selection -> MobileNetV3 trigger -> temporal voting
                                                     |
                                                     +-> Moondream analysis -> MQTT alert

Buffered keyframes -> object detection + depth estimate -> PLY/map artifacts
                                                       -> dashboard snapshots
```

## 3. Model and data status

The configured contextual model is `models/moondream2-q4_k_m.gguf`, a quantized GGUF representation of the pretrained Moondream 2B model. The repository does not contain a validated CCTV-specific Moondream adapter or replacement GGUF. The current hazard-analysis behavior must therefore be described as pretrained-model inference with a structured response constraint, not as a fine-tuned model result.

The repository includes a Colab notebook for supervised fine-tuning through Moondream's hosted service. It validates image paths and labels, creates a shuffled 90/10 example split, performs a preflight query, runs supervised training steps, evaluates structured JSON output, and saves a provider checkpoint identifier. That identifier is not automatically a local GGUF model.

The starter dataset contains 50 image records. Project notes report 15 FIRE, 32 SMOKE, and 3 OTHER_DANGER examples, with no SAFE examples. The notes also identify the need for hard negatives such as steam, fog, glare, headlights, and reflections. A previous reinforcement-learning attempt produced zero validation exact-match and valid-JSON scores. The notebook was changed to use supervised fine-tuning, but the project log does not record a successful subsequent training run.

## 4. Implementation status and limitations

The live capture, keyframe selection, trigger-to-VLM event flow, API, dashboard, MQTT alert interface, and project scripts are represented in code. The following limitations materially affect how results should be interpreted:

- **Mapping is a prototype output.** `MapReconstructor` writes a fixed room point cloud and canned object metadata. Its rebuild method does not fuse the input frames, detections, or depth maps. The rendered views are drawn as a dashboard-style illustration rather than projected from the saved PLY points.
- **Object detection is not fully connected.** The Florence-2 wrapper loads an ONNX session when possible, but the current inference branch returns placeholder detections instead of running the model session.
- **Depth configuration and implementation differ.** The active configuration points to a DepthVLM GGUF file, while the depth estimator attempts to create an ONNX Runtime session. If that fails, the estimator creates a geometric gradient with edge modulation. This fallback is not learned metric depth.
- **Several improvement modules are not in the main runtime path.** SAHI slicing, cascade verification, and class-specific confidence filtering exist as modules or evaluation code, but `src/main.py` does not call them. Temporal voting is wired into the trigger path.
- **Model swapping is partial.** The shared VLM manager handles Moondream and Florence loading. The depth estimator creates its own ONNX session outside that manager, so the “one major model at a time” description does not cover every possible runtime allocation.
- **Some read endpoints accept requests without an API key.** The feed, current-frame, and map-snapshot routes reject an incorrect supplied key but allow the key to be omitted. Deployment security should be reviewed before exposing the backend beyond a trusted network.

## 5. Evaluation evidence

The saved real-image detector result uses a separate Fire/Smoke YOLO checkpoint on a 50-frame CCTV test split with 70 annotated boxes. It reports 61.4% recall, 53.1% precision, and 52.6% mAP@50. This result concerns the YOLO detector experiment; it is not a Moondream fine-tuning result and does not describe the MobileNet-trigger-plus-Moondream live path.

The saved system benchmark reports component figures including 7.11 ms trigger latency, 140.7 FPS trigger throughput, 3.88 seconds total Moondream latency, 10.45 ms depth latency, 2.06 seconds for map generation, 8.04 ms for view rendering, and 1,852.4 MB peak RSS. The benchmark script constructs synthetic frames for its timing runs. These figures can describe that benchmark run, but they do not establish real-CCTV accuracy, sustained camera throughput, thermal behavior, or complete field deployment performance.

The improvement artifacts contain different types of evidence. SAHI measurements use the detector evaluation data and show a small-object recall increase alongside a large precision decrease. Temporal-voting values include a simulation and theoretical calculation. Cascade figures are explicitly projected. Those values should not be combined into a single measured end-to-end score.

No saved evaluation compares pretrained Moondream against a CCTV fine-tuned Moondream checkpoint. Such a comparison remains future work.

## 6. Recommended next steps

1. Expand the image set with SAFE scenes and representative hard negatives. Keep images from each video or camera sequence in one split to reduce near-duplicate leakage.
2. Run the notebook's supervised fine-tuning workflow only after labels and image paths are reviewed. Record the base-model result before training and the fine-tuned result on a held-out sequence set.
3. Confirm how the provider checkpoint can be exported. Convert and quantize a local model only if an export is available, then validate the local GGUF against the hosted checkpoint and the pretrained base.
4. Wire real Florence-2 preprocessing and inference, use a matching depth model/runtime, and make the reconstructor consume actual model outputs before presenting the map as a reconstruction.
5. Repeat live capture, latency, memory, and thermal tests on the target Raspberry Pi hardware. Report sample sizes, hardware, software versions, and failure cases with each metric.

## 7. References

1. Howard, A. et al. “Searching for MobileNetV3.” ICCV 2019. [Conference paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html).
2. Xiao, B. et al. “Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks.” 2023. [arXiv:2311.06242](https://arxiv.org/abs/2311.06242).
3. Yang, L. et al. “Depth Anything V2.” 2024. [arXiv:2406.09414](https://arxiv.org/abs/2406.09414).
4. Moondream. [Fine-tuning documentation](https://docs.moondream.ai/finetuning/).
5. ggml-org. [llama.cpp project documentation](https://github.com/ggml-org/llama.cpp).

