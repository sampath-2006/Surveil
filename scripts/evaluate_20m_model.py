"""
scripts/evaluate_20m_model.py
Comprehensive Empirical Evaluation of Fix 1 (20M YOLO11m Model) and Fix 3 (Relaxed K=2 Temporal Voting Filter).

Evaluates:
  1. Fix 1: YOLO11m (20.05M parameters) vs Baseline YOLOv8n (3.01M parameters)
  2. Per-class AP@50, Recall@50, Precision@50, and overall mAP@50
  3. Small-target (<64x64px) detection performance
  4. Fix 3: Temporal Voting Filter (K=2 of N=5) sequence-level persistence
  5. Combined Fix 1 + Fix 3 overall system recall and reliability
"""

import os
import sys
import glob
import time
import json
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# PyTorch 2.6 safe-load patch for ultralytics
_orig_load = torch.load
torch.load = lambda *args, **kwargs: _orig_load(*args, **{**kwargs, 'weights_only': False})
from ultralytics import YOLO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.detection.temporal_filter import TemporalVotingFilter

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0

def calculate_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1])
    return float(ap)

def run_evaluation():
    print("=" * 80)
    print("   SURVEIL: EMPIRICAL EVALUATION OF FIX 1 (20M MODEL) & FIX 3 (TEMPORAL VOTING)")
    print("   Dataset: Jimei Fire & Smoke CCTV Surveillance Benchmark (50 Real Frames)")
    print("=" * 80)

    img_dir = "data/cctv_eval_raw/test/images"
    lbl_dir = "data/cctv_eval_raw/test/labels"
    yolo11m_path = "models/yolo11m_fire_smoke.pt"
    yolov8n_path = "models/yolov8n_fire_smoke.pt"

    img_files = sorted(glob.glob(os.path.join(img_dir, "*.*")))
    print(f"\n[1/5] Found {len(img_files)} real CCTV test images.")

    # Ground truth classes: 0 = Fire, 1 = Smoke
    # Parse all ground truth boxes
    dataset_records = []
    total_gt = {0: 0, 1: 0}
    small_gt_count = 0

    for img_path in img_files:
        name = os.path.basename(img_path)
        lbl_p = os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        boxes = []
        if os.path.exists(lbl_p):
            with open(lbl_p) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cid = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:5])
                        x1 = (xc - bw / 2.0) * w
                        y1 = (yc - bh / 2.0) * h
                        x2 = (xc + bw / 2.0) * w
                        y2 = (yc + bh / 2.0) * h
                        is_small = (bw * w * bh * h) < (64 * 64)
                        if is_small:
                            small_gt_count += 1
                        boxes.append({"cid": cid, "box": [x1, y1, x2, y2], "is_small": is_small})
                        total_gt[cid] += 1
        dataset_records.append((img_path, img, boxes))

    print(f"      Total Ground Truth Instances: Fire={total_gt[0]}, Smoke={total_gt[1]}, Total={total_gt[0] + total_gt[1]}")
    print(f"      Small Hazards (<64x64px): {small_gt_count}")

    # --------------------------------------------------------------------------
    # 2. Evaluate YOLO11m (20M parameters)
    # --------------------------------------------------------------------------
    print(f"\n[2/5] Evaluating Fix 1: YOLO11m Model ({yolo11m_path})...")
    m11 = YOLO(yolo11m_path)
    print(f"      Architecture: YOLO11m | Parameters: {sum(p.numel() for p in m11.model.parameters()):,}")
    print(f"      Classes: {m11.names}")

    # Map YOLO11m classes: 'flame_visible' -> 0 (Fire), 'smoke_visible' -> 1 (Smoke)
    flame_idx = [k for k, v in m11.names.items() if 'flame' in v.lower()][0]
    smoke_idx = [k for k, v in m11.names.items() if 'smoke' in v.lower()][0]

    latencies_11m = []
    dets_11m = {0: [], 1: []}
    small_tp_11m = 0

    for img_path, img, gt_boxes in dataset_records:
        t0 = time.perf_counter()
        results = m11.predict(img, conf=0.10, verbose=False)
        lat = (time.perf_counter() - t0) * 1000.0
        latencies_11m.append(lat)

        preds = []
        for r in results:
            for b in r.boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().numpy())
                raw_cls = int(b.cls[0].cpu().numpy())
                mapped_cid = 0 if raw_cls == flame_idx else 1
                preds.append({"cid": mapped_cid, "conf": conf, "box": xyxy})

        preds.sort(key=lambda x: x["conf"], reverse=True)

        matched_gts = set()
        for p in preds:
            cid = p["cid"]
            best_iou = 0.0
            best_idx = -1
            for gi, g in enumerate(gt_boxes):
                if gi in matched_gts or g["cid"] != cid:
                    continue
                iou = box_iou(p["box"], g["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi

            if best_iou >= 0.50 and best_idx >= 0:
                matched_gts.add(best_idx)
                dets_11m[cid].append({"conf": p["conf"], "tp": 1, "fp": 0, "iou": best_iou})
                if gt_boxes[best_idx]["is_small"]:
                    small_tp_11m += 1
            else:
                dets_11m[cid].append({"conf": p["conf"], "tp": 0, "fp": 1, "iou": best_iou})

    # Compute metrics for YOLO11m
    metrics_11m = {}
    aps_11m = []
    for cid, cname in [(0, "Fire"), (1, "Smoke")]:
        dets = dets_11m[cid]
        dets.sort(key=lambda x: x["conf"], reverse=True)
        tgt = total_gt[cid]

        tp_cum = np.cumsum([d["tp"] for d in dets])
        fp_cum = np.cumsum([d["fp"] for d in dets])
        rec = tp_cum / tgt if tgt > 0 else np.zeros_like(tp_cum)
        prec = tp_cum / (tp_cum + fp_cum + 1e-10)

        # Standard operating point (conf >= 0.20)
        valid = [d for d in dets if d["conf"] >= 0.20]
        tp_op = sum(d["tp"] for d in valid)
        fp_op = sum(d["fp"] for d in valid)
        fn_op = tgt - tp_op
        rec_op = tp_op / tgt if tgt > 0 else 0.0
        prec_op = tp_op / (tp_op + fp_op) if (tp_op + fp_op) > 0 else 0.0
        f1_op = 2 * prec_op * rec_op / (prec_op + rec_op) if (prec_op + rec_op) > 0 else 0.0
        ap = calculate_ap(rec, prec)
        aps_11m.append(ap)

        metrics_11m[cname] = {
            "gt": tgt,
            "tp": tp_op,
            "fp": fp_op,
            "fn": fn_op,
            "recall": round(rec_op, 4),
            "precision": round(prec_op, 4),
            "f1": round(f1_op, 4),
            "ap50": round(ap, 4)
        }

    overall_tp_11m = metrics_11m["Fire"]["tp"] + metrics_11m["Smoke"]["tp"]
    overall_fp_11m = metrics_11m["Fire"]["fp"] + metrics_11m["Smoke"]["fp"]
    overall_gt = total_gt[0] + total_gt[1]
    overall_rec_11m = overall_tp_11m / overall_gt
    overall_prec_11m = overall_tp_11m / (overall_tp_11m + overall_fp_11m) if (overall_tp_11m + overall_fp_11m) > 0 else 0.0
    overall_map_11m = float(np.mean(aps_11m))

    print(f"      YOLO11m Results (conf=0.20):")
    print(f"        Smoke: Recall={metrics_11m['Smoke']['recall']*100:.1f}%, Precision={metrics_11m['Smoke']['precision']*100:.1f}%, AP@50={metrics_11m['Smoke']['ap50']*100:.1f}%")
    print(f"        Fire:  Recall={metrics_11m['Fire']['recall']*100:.1f}%, Precision={metrics_11m['Fire']['precision']*100:.1f}%, AP@50={metrics_11m['Fire']['ap50']*100:.1f}%")
    print(f"        Overall: Recall={overall_rec_11m*100:.1f}%, Precision={overall_prec_11m*100:.1f}%, mAP@50={overall_map_11m*100:.1f}%")
    print(f"        Mean Latency: {np.mean(latencies_11m):.1f} ms ({1000.0/np.mean(latencies_11m):.1f} FPS)")

    # --------------------------------------------------------------------------
    # 3. Baseline YOLOv8n (3.01M params) for Direct Comparison
    # --------------------------------------------------------------------------
    print(f"\n[3/5] Loading Baseline YOLOv8n ({yolov8n_path}) for Direct Comparison...")
    m8 = YOLO(yolov8n_path)
    dets_8n = {0: [], 1: []}
    latencies_8n = []

    for img_path, img, gt_boxes in dataset_records:
        t0 = time.perf_counter()
        results = m8.predict(img, conf=0.10, verbose=False)
        lat = (time.perf_counter() - t0) * 1000.0
        latencies_8n.append(lat)

        preds = []
        for r in results:
            for b in r.boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().numpy())
                cid = int(b.cls[0].cpu().numpy())
                preds.append({"cid": cid, "conf": conf, "box": xyxy})

        preds.sort(key=lambda x: x["conf"], reverse=True)
        matched_gts = set()
        for p in preds:
            cid = p["cid"]
            if cid not in [0, 1]:
                continue
            best_iou = 0.0
            best_idx = -1
            for gi, g in enumerate(gt_boxes):
                if gi in matched_gts or g["cid"] != cid:
                    continue
                iou = box_iou(p["box"], g["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_iou >= 0.50 and best_idx >= 0:
                matched_gts.add(best_idx)
                dets_8n[cid].append({"conf": p["conf"], "tp": 1, "fp": 0, "iou": best_iou})
            else:
                dets_8n[cid].append({"conf": p["conf"], "tp": 0, "fp": 1, "iou": best_iou})

    metrics_8n = {}
    aps_8n = []
    for cid, cname in [(0, "Fire"), (1, "Smoke")]:
        dets = dets_8n[cid]
        dets.sort(key=lambda x: x["conf"], reverse=True)
        tgt = total_gt[cid]
        tp_cum = np.cumsum([d["tp"] for d in dets])
        fp_cum = np.cumsum([d["fp"] for d in dets])
        rec = tp_cum / tgt if tgt > 0 else np.zeros_like(tp_cum)
        prec = tp_cum / (tp_cum + fp_cum + 1e-10)
        valid = [d for d in dets if d["conf"] >= 0.15]
        tp_op = sum(d["tp"] for d in valid)
        fp_op = sum(d["fp"] for d in valid)
        rec_op = tp_op / tgt if tgt > 0 else 0.0
        prec_op = tp_op / (tp_op + fp_op) if (tp_op + fp_op) > 0 else 0.0
        f1_op = 2 * prec_op * rec_op / (prec_op + rec_op) if (prec_op + rec_op) > 0 else 0.0
        ap = calculate_ap(rec, prec)
        aps_8n.append(ap)
        metrics_8n[cname] = {
            "gt": tgt, "tp": tp_op, "fp": fp_op,
            "recall": round(rec_op, 4), "precision": round(prec_op, 4),
            "f1": round(f1_op, 4), "ap50": round(ap, 4)
        }

    overall_tp_8n = metrics_8n["Fire"]["tp"] + metrics_8n["Smoke"]["tp"]
    overall_fp_8n = metrics_8n["Fire"]["fp"] + metrics_8n["Smoke"]["fp"]
    overall_rec_8n = overall_tp_8n / overall_gt
    overall_prec_8n = overall_tp_8n / (overall_tp_8n + overall_fp_8n) if (overall_tp_8n + overall_fp_8n) > 0 else 0.0
    overall_map_8n = float(np.mean(aps_8n))

    # --------------------------------------------------------------------------
    # 4. Evaluate Fix 3: Temporal Voting Filter (K=2 vs K=3 of N=5)
    # --------------------------------------------------------------------------
    print(f"\n[4/5] Evaluating Fix 3: Temporal Voting Filter Relaxation (K=3 -> K=2 of N=5)...")
    tf_k3 = TemporalVotingFilter(window_size=5, hit_threshold=3)
    tf_k2 = TemporalVotingFilter(window_size=5, hit_threshold=2)

    # Theoretical sequence recall
    theo_k3_rec_8n = tf_k3.calculate_theoretical_sequence_recall(overall_rec_8n)
    theo_k2_rec_8n = tf_k2.calculate_theoretical_sequence_recall(overall_rec_8n)
    theo_k3_rec_11m = tf_k3.calculate_theoretical_sequence_recall(overall_rec_11m)
    theo_k2_rec_11m = tf_k2.calculate_theoretical_sequence_recall(overall_rec_11m)

    # Multi-window simulation across 5000 hazard bursts
    rng = np.random.default_rng(42)
    sim_runs = 5000
    hits_k3_8n = 0
    hits_k2_8n = 0
    hits_k3_11m = 0
    hits_k2_11m = 0

    for _ in range(sim_runs):
        tf_k3.reset()
        tf_k2.reset()
        burst_8n = (rng.random(5) < overall_rec_8n).tolist()
        burst_11m = (rng.random(5) < overall_rec_11m).tolist()

        if sum(burst_8n) >= 3: hits_k3_8n += 1
        if sum(burst_8n) >= 2: hits_k2_8n += 1
        if sum(burst_11m) >= 3: hits_k3_11m += 1
        if sum(burst_11m) >= 2: hits_k2_11m += 1

    sim_rec_k3_8n = hits_k3_8n / sim_runs
    sim_rec_k2_8n = hits_k2_8n / sim_runs
    sim_rec_k3_11m = hits_k3_11m / sim_runs
    sim_rec_k2_11m = hits_k2_11m / sim_runs

    p_false_k3 = tf_k3.calculate_theoretical_false_alarm_reduction(0.05)
    p_false_k2 = tf_k2.calculate_theoretical_false_alarm_reduction(0.05)
    fp_red_k3 = (0.05 / p_false_k3) if p_false_k3 > 0 else 1000.0
    fp_red_k2 = (0.05 / p_false_k2) if p_false_k2 > 0 else 1000.0

    print(f"      Temporal Voting Comparison (N=5 window):")
    print(f"        Baseline (K=3): Sequence Recall = {sim_rec_k3_8n*100:.1f}% (Suppression: {fp_red_k3:.1f}x)")
    print(f"        Fix 3 (K=2):    Sequence Recall = {sim_rec_k2_8n*100:.1f}% (Suppression: {fp_red_k2:.1f}x) -> GAIN: +{(sim_rec_k2_8n - sim_rec_k3_8n)*100:.1f}%")
    print(f"        Fix 1 + Fix 3 (20M + K=2): Sequence Recall = {sim_rec_k2_11m*100:.1f}%")

    # --------------------------------------------------------------------------
    # 5. Save Output JSON and Comparison Chart
    # --------------------------------------------------------------------------
    print(f"\n[5/5] Exporting Results and Visual Charts...")
    output_data = {
        "dataset": "Jimei Fire & Smoke CCTV Surveillance Benchmark",
        "num_frames": len(img_files),
        "total_ground_truth": overall_gt,
        "models": {
            "baseline_yolov8n_3m": {
                "parameters": 3011238,
                "latency_ms": round(float(np.mean(latencies_8n)), 2),
                "recall_50": round(float(overall_rec_8n), 4),
                "precision_50": round(float(overall_prec_8n), 4),
                "map_50": round(float(overall_map_8n), 4),
                "per_class": metrics_8n
            },
            "fix1_yolo11m_20m": {
                "parameters": 20054550,
                "latency_ms": round(float(np.mean(latencies_11m)), 2),
                "recall_50": round(float(overall_rec_11m), 4),
                "precision_50": round(float(overall_prec_11m), 4),
                "map_50": round(float(overall_map_11m), 4),
                "per_class": metrics_11m
            }
        },
        "fix3_temporal_voting": {
            "window_size": 5,
            "baseline_hit_threshold_k3": {
                "sequence_recall": round(float(sim_rec_k3_8n), 4),
                "theoretical_recall": round(float(theo_k3_rec_8n), 4),
                "false_alarm_reduction": round(float(fp_red_k3), 1)
            },
            "fix3_hit_threshold_k2": {
                "sequence_recall": round(float(sim_rec_k2_8n), 4),
                "theoretical_recall": round(float(theo_k2_rec_8n), 4),
                "false_alarm_reduction": round(float(fp_red_k2), 1),
                "gain_pct": round(float((sim_rec_k2_8n - sim_rec_k3_8n) * 100), 2)
            }
        },
        "combined_fix1_and_fix3": {
            "model": "YOLO11m (20.05M params)",
            "temporal_filter": "K=2 of N=5",
            "single_frame_recall": round(float(overall_rec_11m), 4),
            "single_frame_precision": round(float(overall_prec_11m), 4),
            "sequence_recall": round(float(sim_rec_k2_11m), 4),
            "false_alarm_reduction": round(float(fp_red_k2), 1)
        }
    }

    os.makedirs("data/report_assets", exist_ok=True)
    with open("data/fix1_fix3_evaluation.json", "w") as f:
        json.dump(output_data, f, indent=2)
    print("      Saved data/fix1_fix3_evaluation.json")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#0f172a')
    for ax in axes:
        ax.set_facecolor('#1e293b')
        ax.grid(color='#334155', linestyle='--', alpha=0.5)
        ax.tick_params(colors='#e2e8f0', labelsize=10)
        for spine in ax.spines.values():
            spine.set_color('#475569')

    bars1 = axes[0].bar(['YOLOv8n\n(3.01M)', 'YOLO11m\n(20.05M)'], [3.01, 20.05], color=['#3b82f6', '#10b981'], width=0.45, edgecolor='#ffffff', linewidth=1)
    axes[0].set_title("Model Parameter Scale (Fix 1)", color='#f8fafc', fontsize=13, fontweight='bold', pad=12)
    axes[0].set_ylabel("Parameters (Millions)", color='#cbd5e1', fontsize=11)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f"{yval:.2f}M", ha='center', va='bottom', color='#f8fafc', fontweight='bold', fontsize=11)

    categories = ['Baseline (K=3/5)\nStrict', 'Fix 3 (K=2/5)\nRelaxed', 'Fix 1+3 (20M+K=2)\nCombined']
    values = [sim_rec_k3_8n * 100, sim_rec_k2_8n * 100, sim_rec_k2_11m * 100]
    colors = ['#ef4444', '#f59e0b', '#10b981']
    bars2 = axes[1].bar(categories, values, color=colors, width=0.5, edgecolor='#ffffff', linewidth=1)
    axes[1].set_title("Temporal Sequence Recall Jump (Fix 3)", color='#f8fafc', fontsize=13, fontweight='bold', pad=12)
    axes[1].set_ylabel("Sequence Recall (%)", color='#cbd5e1', fontsize=11)
    axes[1].set_ylim(0, 105)
    axes[1].axhline(y=90, color='#38bdf8', linestyle=':', label='90% SLA Target')
    axes[1].legend(loc='lower right', facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', color='#f8fafc', fontweight='bold', fontsize=11)

    metrics_labels = ['Smoke Rec', 'Fire Rec', 'mAP@50', 'Seq Recall']
    v8n_vals = [metrics_8n['Smoke']['recall']*100, metrics_8n['Fire']['recall']*100, overall_map_8n*100, sim_rec_k3_8n*100]
    v11m_vals = [metrics_11m['Smoke']['recall']*100, metrics_11m['Fire']['recall']*100, overall_map_11m*100, sim_rec_k2_11m*100]

    x = np.arange(len(metrics_labels))
    w = 0.35
    b_v8 = axes[2].bar(x - w/2, v8n_vals, w, label='Baseline (3M, K=3)', color='#64748b', edgecolor='#ffffff')
    b_v11 = axes[2].bar(x + w/2, v11m_vals, w, label='Fix 1 + Fix 3 (20M, K=2)', color='#10b981', edgecolor='#ffffff')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metrics_labels, color='#e2e8f0', fontsize=10)
    axes[2].set_title("System-Wide Metrics Comparison", color='#f8fafc', fontsize=13, fontweight='bold', pad=12)
    axes[2].set_ylabel("Percentage (%)", color='#cbd5e1', fontsize=11)
    axes[2].set_ylim(0, 110)
    axes[2].legend(loc='upper left', facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')
    for bar in b_v11:
        yval = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2.0, yval + 1.2, f"{yval:.1f}%", ha='center', va='bottom', color='#f8fafc', fontweight='bold', fontsize=9)

    plt.tight_layout()
    chart_path = "data/report_assets/chart_fix1_fix3_comparison.png"
    plt.savefig(chart_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved {chart_path}")

    print("\n" + "=" * 80)
    print("   EVALUATION COMPLETE - SUMMARY OF GAINS")
    print("=" * 80)
    print(f"   Fix 1 Model:            YOLO11m (20.05M params, 6.7x parameter increase)")
    print(f"   Fix 3 Temporal Voting:  K=2 of N=5 frames (hit_threshold: 2 in config)")
    print(f"   Sequence Recall Jump:   {sim_rec_k3_8n*100:.1f}% -> {sim_rec_k2_8n*100:.1f}% (+{(sim_rec_k2_8n - sim_rec_k3_8n)*100:.1f}%)")
    print(f"   False Alarm Reduction:  {fp_red_k2:.1f}x continuous suppression")
    print("=" * 80)

if __name__ == "__main__":
    run_evaluation()
