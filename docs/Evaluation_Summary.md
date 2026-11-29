# Evaluation Summary and Interpretation

**Status snapshot: 27 November 2026**

This note summarizes evaluation files currently stored in the repository. It identifies the evaluated component and the limits that should accompany each result.

## Saved Fire and Smoke detector result

`data/real_cctv_evaluation.json` records a YOLOv8n experiment on the Jimei Fire and Smoke CCTV test split. The artifact reports 50 images and 70 ground-truth boxes.

| Metric | Saved result |
| --- | ---: |
| Recall at IoU 0.50 | 61.43% |
| Precision at IoU 0.50 | 53.09% |
| mAP@50 | 52.56% |
| Mean model latency | 191.51 ms per image |
| Throughput | 5.2 images per second |

These results concern a separate YOLO Fire/Smoke detector evaluation. The main runtime's fast trigger is MobileNetV3, and contextual analysis uses pretrained Moondream. These detector results are not Moondream scores and should not be described as end-to-end results for the main runtime.

## Improvement experiments

`data/improvements_evaluation.json` reports a SAHI run with 64.29% recall, 19.40% precision, and 33.33% small-object recall, compared with 22.22% small-object recall in its baseline. The saved results show a recall increase and small-object gain with a substantial precision reduction.

The same artifact records a 71.7% simulated sequence recall for K=3 of N=5. Its 99.15% value is a theoretical sequence-recall calculation under an independence assumption; it is not an observed continuous-video result. A later K=2 experiment also reports an improved sequence estimate with less false-alarm suppression. This is a tradeoff, not a universal accuracy gain.

The cascade artifact reports 88.5% recall and 91.2% precision as **projected** values. They are not measured VLM verification outcomes. The cascade module is not connected to the main runtime.

## Saved component benchmark

`data/benchmark_results.json` is timestamped 12 October 2026 and reports:

| Component | Saved result |
| --- | ---: |
| SSIM keyframe gating | 6.37 ms per comparison |
| MobileNetV3 trigger | 7.11 ms, 140.7 FPS |
| Moondream total request | 3.88 s |
| Depth estimator | 10.45 ms, reported range 0.7 to 4.5 m |
| Map rebuild | 2.06 s, 4,800 vertices |
| Novel-view render | 8.04 ms |
| Peak RSS | 1,852.4 MB |

Interpretation limits:

- `scripts/benchmark_models.py` creates synthetic room frames for its timing run. The output therefore measures the selected code path on those fixtures, not real CCTV recognition accuracy.
- The script allows mock fallbacks when model loading fails. The output alone does not prove that every component used its intended production model.
- The saved JSON identifies the target hardware profile as `rpi5_16gb`. It does not include a complete reproducibility record of board identity, cooling, camera, software build, and repeated-run variability.
- The report prose gives 3.01 seconds as Moondream generation time and 3.88 seconds as total time. The JSON stores 3.88 seconds as the benchmark latency. Keep those definitions separate.
- The synthetic mapping code generates a fixed point cloud and illustrated views. Its timing is not evidence of accurate 3D reconstruction.

## Claims that are not supported by current saved evaluations

- CCTV-specific improvement in Moondream accuracy after fine-tuning.
- Real-camera event-level recall or false alarms per hour for the integrated runtime.
- Metric depth accuracy against a depth ground-truth dataset.
- Accurate reconstruction of an observed room from camera frames.
- Sustained Raspberry Pi thermals, memory use, or performance under a live 30 FPS feed.

## Recommended experiment before final submission

Use a held-out set grouped by recording or camera, with SAFE footage and hard negatives. Report the number of videos, frames, and labeled events. Evaluate the base Moondream model before any training and compare it with a fine-tuned checkpoint using identical prompts and decoding. For the integrated system, report event-level recall, precision, false alarms per hour, trigger-to-alert latency, and runtime resource use on the target Raspberry Pi. Keep measured values, simulation results, and projected values in separate tables.

## Repository artifacts

- [Saved component benchmark](../data/benchmark_results.json), produced by [the benchmark script](../scripts/benchmark_models.py)
- [Saved real-image detection result](../data/real_cctv_evaluation.json), produced by [the dataset evaluator](../scripts/evaluate_dataset.py)
- [Improvement comparison results](../data/improvements_evaluation.json)
- [Model and temporal experiment results](../data/fix1_fix3_evaluation.json)
- [Class-threshold experiment results](../data/fix4_evaluation.json)

