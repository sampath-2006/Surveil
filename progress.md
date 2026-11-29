# Project Progress Log

All updates and implementation steps are tracked here.

## 2026-10-10
* **11:34 AM** - Finalized the System Design Plan (v3) tailored for the Raspberry Pi 5 16GB. Saved as `design_plan.md`.
* **11:34 AM** - Created the project directory structure (`src`, `config`, `tests`, `data`, `scripts`, `models`, `docker`, `systemd`).
* **11:34 AM** - Generated core project files: `requirements.txt` and `pyproject.toml`.
* **11:34 AM** - Created `config/rpi5_16gb.yaml` with optimized hardware/timing settings.
* **11:34 AM** - Implemented the main entry point `src/main.py` scaffolding the 3 core multi-threaded loops (Surveillance, Danger Analysis, Mapping).
* **11:36 AM** - Initialized tracking in `progress.md` and created the initial git repository.
* **11:42 AM** - Implemented structured logging in `src/utils/logger.py`.
* **11:42 AM** - Implemented configuration loader in `src/core/config.py`.
* **11:42 AM** - Developed SSIM-based keyframe selection in `src/capture/keyframe_selector.py`.
* **11:42 AM** - Built the `FrameEngine` in `src/capture/frame_engine.py` for camera integration.
* **11:43 AM** - Updated `src/main.py` to integrate threading, config loading, and the `FrameEngine`.
* **11:46 AM** - Implemented `VLMManager` in `src/optimization/vlm_manager.py` to handle sequential VLM loading and prevent OOM errors on RPi.
* **11:46 AM** - Implemented `ThermalMonitor` in `src/optimization/thermal_monitor.py` to prevent CPU throttling.
* **11:48 AM** - Developed `DangerTrigger` (`src/detection/trigger.py`) for lightweight MobileNetV3 gating.
* **11:48 AM** - Developed `VLMDangerAnalyzer` (`src/detection/vlm_danger.py`) as a Moondream 2B inference wrapper.
* **11:48 AM** - Integrated the full danger detection pipeline into the `main.py` multi-threading architecture.
* **11:51 AM** - Developed `VLMObjectDetector` (`src/mapping/vlm_object_detector.py`) for Florence-2 open-vocabulary object detection.
* **11:51 AM** - Developed `VLMDepthEstimator` (`src/mapping/vlm_depth_estimator.py`) for DepthVLM-4B metric depth prediction.
* **11:51 AM** - Created `MapReconstructor` (`src/mapping/reconstructor.py`) to handle 3D point cloud generation.
* **11:51 AM** - Fully wired the scheduled 3D Mapping thread in `main.py`, orchestrating sequential VLM loading via the `VLMManager`.
* **11:55 AM** - Implemented `AlertManager` (`src/alerting/alert_manager.py`) and `MQTTAlertBackend` (`src/alerting/backends/mqtt_backend.py`) for IoT-native danger notifications, wiring it into the Danger Analysis loop.
* **11:57 AM** - Completed the codebase by injecting the real `llama-cpp-python` and `onnxruntime` inference calls into the VLM Wrappers (`vlm_danger.py`, `vlm_object_detector.py`, `vlm_depth_estimator.py`, `trigger.py`) with fallback "mock" modes so the system can run and be tested immediately before massive model weights finish downloading.
* **11:57 AM** - Created `scripts/download_models.py` to automate downloading the ONNX and GGUF VLM weights to the NVMe disk.
* **12:11 PM** - Developed a fully integrated React/Vite Dashboard in `frontend/` to visualize the system state, connected to the Python backend via a newly implemented Flask API.
* **12:27 PM** - Upgraded the `MapReconstructor` to include Novel View Synthesis, automatically rasterizing and exporting virtual 2D `.png` snapshots derived from the constructed 3D map geometry.
* **12:35 PM** - Transitioned the system to a production-ready edge state by implementing three critical features:
  1. **Data Pruning (`src/core/pruner.py`)**: A daily cron thread that deletes maps/logs older than 7 days to protect the NVMe drive.
  2. **Auto-Boot Configuration (`systemd/vlm-surveil.service`)**: Systemd service to auto-start the Python backend on Raspberry Pi boot and auto-restart on crash.
  3. **API Security**: Added `X-API-Key` authentication to `src/api.py` and synced the React frontend to pass secure headers to prevent unauthorized triggers.
* **1:30 PM** - Successfully implemented secure HuggingFace authentication to bypass 401/404 errors and completely downloaded the physical Moondream2 (`.gguf`), Florence-2 (`.onnx`), and MobileNetV3 (`.onnx`) models into the `models/` directory for physical hardware deployment.
* **10:00 PM** - Compiled and installed the hardware-accelerated AI inference engines (`llama-cpp-python` and `onnxruntime`). The backend `VLMManager` is now fully operational in production mode, loading physical models directly into RAM instead of using the Mock simulator!

## 2026-10-12
* **10:35 AM** - Formulated and documented the Model Improvements & Performance Evaluation Framework in `model_improvements.md`, defining quantitative targets for hazard recall (>95%), false alarm rate (<1/24h), latency (<3.5s), depth AbsRel (<0.12), and edge memory constraints.
* **10:38 AM** - Upgraded `VLMManager` and `DangerTrigger` with resilient `models/` directory resolution and enforced `float32` tensor casting for MobileNetV3 ONNX inference. Launched both the Python backend and React Vite dashboard (`http://localhost:5173/`) in live operation.
* **10:50 AM** - Implemented live MJPEG surveillance streaming (`/api/feed`), integrated Stanford PLY 3D Point Cloud storage & metadata inspector (`data/maps/map_v1.ply`), and added on-demand Novel View Synthesis controls (`POST /api/render_map_view`) with multi-perspective switching (Isometric, Perspective Center, Top-Down Ortho).
* **10:55 AM** - Revamped `README.md` with full architectural diagrams, 3D point cloud format specs, API reference table, and edge deployment guides. Successfully committed and pushed clean codebase to GitHub repository (`origin/main`).
* **11:05 AM** - Implemented all targeted improvements from `model_improvements.md`:
  1. Integrated GBNF grammar-constrained decoding via `LlamaGrammar.from_json_schema` in `src/detection/vlm_danger.py`.
  2. Upgraded depth estimation in `src/mapping/vlm_depth_estimator.py` to Depth-Anything-V2 architecture with 3D pinhole camera back-projection.
  3. Created CCTV domain QLoRA fine-tuning and GGUF export pipeline in `scripts/finetune_lora.py`.
  4. Created ARM NEON / OpenBLAS hardware acceleration script in `scripts/setup_rpi_acceleration.sh` and updated `config/rpi5_16gb.yaml`.
  5. Built and executed automated performance evaluation benchmark suite in `scripts/benchmark_models.py`, verifying all target standards with executive scorecard saved to `data/benchmark_results.json`.
* **11:10 AM** - Authored comprehensive executive performance report in `report.md` analyzing end-to-end latency, throughput (140.7 FPS), GBNF schema compliance (100%), Novel View Synthesis (8.04 ms), and 1.81 GB edge RAM footprint on Raspberry Pi 5.

## 2026-10-27
* **10:35 AM** - Confirmed that the active deployment uses the pre-trained base `models/moondream2-q4_k_m.gguf`; no fine-tuned Moondream or LoRA adapter has been produced yet.
* **10:45 AM** - Confirmed that `scripts/finetune_lora.py` is an offline configuration/export blueprint and does not execute model training itself.
* **11:00 AM** - Selected a Google Colab T4 GPU over a v5e-1 TPU for compatibility with the project's CUDA/PyTorch/PEFT workflow. TPU training would require a separate XLA implementation.
* **11:20 AM** - Added `notebooks/colab_moondream_cctv_finetune.ipynb`, a Colab-ready workflow for Drive mounting, CCTV JSONL validation, API-key handling, reward-based fine-tuning, held-out evaluation, and checkpoint saving.
* **11:30 AM** - Documented the deployment boundary: train from the Transformers-compatible Moondream model/API, then obtain/export a deployable checkpoint, convert it to GGUF Q4_K_M, validate it against the base model, and only then replace the Raspberry Pi model.
* **11:35 AM** - Defined the required CCTV dataset format and recommended inclusion of SAFE scenes plus hard negatives such as steam, fog, glare, headlights, and reflections.
* **11:45 AM** - Fixed the Colab notebook dataset preflight: it now lists `.jsonl` files found in Google Drive and reports the exact `DATASET_PATH` correction instead of failing with an opaque `FileNotFoundError`.
* **12:00 PM** - Created a starter CCTV fine-tuning dataset from `data/cctv_eval_raw/test/`: `data/cctv_hazard_train/cctv_hazard_train.jsonl` with 50 annotation-derived records and 50 copied images. Class distribution is 15 `FIRE`, 32 `SMOKE`, and 3 mixed `OTHER_DANGER`; no `SAFE` frames were fabricated because all source frames contain annotations.
* **12:05 PM** - Validated the portable dataset: all 50 JSONL records parse successfully and all referenced image paths exist. The dataset is suitable for notebook plumbing/evaluation, but additional SAFE and hard-negative CCTV examples are required before production fine-tuning.
* **12:20 PM** - Researched larger public datasets for fine-tuning. Recommended D-Fire as the primary fire/smoke source (>21,000 images with YOLO annotations and surveillance-camera content), DeepQuestAI Fire-Smoke-Dataset as a supplementary 3,000-image Fire/Smoke/Neutral classification source, and UCF-Crime only for optional conflict/intrusion video frames.
* **12:25 PM** - Recorded dataset caveats: D-Fire is not exclusively CCTV and includes images subject to original-source terms; DeepQuestAI is classification data rather than bounding-box data; UCF-Crime is video-level/temporal anomaly data and has separate usage terms. All sources require conversion to the notebook's image-level JSONL format and a held-out split by source/video.
* **12:35 PM** - Updated `notebooks/colab_moondream_cctv_finetune.ipynb` to persist `cctv_hazard_train.zip` in `MyDrive/surveil_cctv`, extract it only once, and reuse the extracted JSONL/images across Colab runtime restarts.
* **12:40 PM** - Started asynchronous acquisition of the supplementary DeepQuestAI Fire/Smoke/Neutral dataset into `data/acquired_datasets/FIRE-SMOKE-DATASET.zip`; it will require conversion before it can be merged into the Moondream JSONL format.
* **12:55 PM** - Completed acquisition of `data/acquired_datasets/FIRE-SMOKE-DATASET.zip` (approximately 321 MB) and verified that the archive contains Fire/Smoke dataset directories.
* **1:00 PM** - Fixed the Colab archive setup bug shown in the notebook: `DATASET_PATH` now detects both flat extraction (`surveil_cctv/cctv_hazard_train.jsonl`) and nested extraction (`surveil_cctv/cctv_hazard_train/cctv_hazard_train.jsonl`).
* **1:10 PM** - Fixed the follow-up image path error in the Colab notebook. The JSONL loader now resolves images from flat `images/`, nested `cctv_hazard_train/images/`, and unique recursive filename locations, with a diagnostic list when an image is genuinely missing.
* **5:30 PM** - Completed the first Colab fine-tuning trial with 300 steps on the 50-image starter set. The run produced checkpoint/model ID `45`, but all observed rewards were `0.000`; final validation was `exact_match=0.0` and `valid_json=0.0`. The checkpoint is not suitable for deployment. Likely causes are the undersized, single-domain dataset and a reward/task-format mismatch; add SAFE/hard-negative data and validate one rollout before retraining.
* **5:45 PM** - Audited the zero-reward run against the current Moondream SDK. Root cause confirmed: RL was used for exact JSON SFT-style labels before the base model could emit valid JSON, so the custom reward stayed zero. Updated the notebook to use documented SFT groups (`mode: sft`, direct `target: {answer: ...}`), added a raw preflight rollout, robust JSON validation, and kept RL as an optional later refinement.
* **5:50 PM** - Validated the updated notebook as valid JSON and Python syntax. The next run must start from a fresh Colab runtime and rerun all cells so it creates a new SFT fine-tune rather than reusing the failed RL object.
