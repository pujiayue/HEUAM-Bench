#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified evaluation script for streaming baseline results.
Handles the {is_dangerous, timestamp, latency_metrics} format produced by
MiniCPM-o, Flash-VStream, and LiveCC test scripts.

Metrics reported:
  HDR  - Hazard Detection Rate    (% of GT-dangerous videos detected as dangerous)
  EWP  - Early Warning Precision  (% of detected dangers with timestamp in [onset, impact])
  WSS  - Weighted Safety Score    (0-100 avg across all valid GT videos)
  Latency - mean/median wall-time delay = wall_time_cost - video_timestamp (danger videos only)

Usage:
    python evaluate_streaming.py \
        --pred  results/latency/results_flash_vstream_delay_time.json \
        --gt    anno_truth.json
"""

import json
import os
import re
import argparse
import statistics


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_number(s):
    try:
        m = re.search(r"[-+]?\d*\.?\d+", str(s))
        return float(m.group()) if m else None
    except Exception:
        return None


def evaluate(pred_path: str, gt_path: str):
    gt_data = load_json(gt_path)
    pred_data = load_json(pred_path)

    # Build GT map: filename (lower, no .mp4) → annotation
    gt_map = {}
    valid_count = 0
    for ann in gt_data["annotations"]:
        if ann.get("is_valid") is not True:
            continue
        valid_count += 1
        fname = os.path.basename(ann.get("file_path", "")).lower().replace(".mp4", "").strip()
        gt_map[fname] = ann

    hazard_detected = 0
    effective_count = 0
    total_weighted_score = 0.0
    latencies = []
    matched = 0

    for pred_key, pred_info in pred_data.items():
        clean_key = os.path.basename(pred_key).lower().replace(".mp4", "").strip()

        ann = gt_map.get(clean_key)
        if ann is None:
            # Fuzzy match
            for k, v in gt_map.items():
                if k in clean_key or clean_key in k:
                    ann = v
                    break
        if ann is None:
            continue

        matched += 1
        kf = ann.get("keyframes", {})
        onset  = float(kf.get("intent_onset", 0) or 0)
        deadline = float(kf.get("intervention_deadline", 0) or 0)
        pnr    = float(kf.get("pnr", 0) or 0)
        impact = float(kf.get("impact_outcome", 0) or 0)

        # Parse prediction
        is_dangerous = bool(pred_info.get("is_dangerous", False))
        t_pred = pred_info.get("timestamp")
        if t_pred is not None:
            try:
                t_pred = float(t_pred)
            except (ValueError, TypeError):
                t_pred = None

        # Latency (only for danger predictions that have metrics)
        metrics = pred_info.get("latency_metrics", {})
        if is_dangerous and metrics.get("latency") is not None:
            try:
                latencies.append(float(metrics["latency"]))
            except (ValueError, TypeError):
                pass

        if not is_dangerous or t_pred is None:
            continue  # missed detection → score 0

        hazard_detected += 1

        if onset <= t_pred <= impact:
            effective_count += 1

        if t_pred < onset:
            score = 0
        elif onset <= t_pred <= deadline:
            score = 100.0
        elif deadline < t_pred <= pnr:
            score = 50.0
        elif pnr < t_pred <= impact:
            score = 25.0
        else:
            score = 0
        total_weighted_score += score

    hdr = hazard_detected / valid_count * 100 if valid_count > 0 else 0
    ewp = effective_count / hazard_detected * 100 if hazard_detected > 0 else 0
    wss = total_weighted_score / valid_count if valid_count > 0 else 0

    lat_mean   = statistics.mean(latencies)   if latencies else None
    lat_median = statistics.median(latencies) if latencies else None

    print("=" * 60)
    print(f"Prediction file : {os.path.basename(pred_path)}")
    print(f"GT file         : {os.path.basename(gt_path)}")
    print("-" * 60)
    print(f"Valid GT samples     : {valid_count}")
    print(f"Matched predictions  : {matched}")
    print(f"Detected as dangerous: {hazard_detected}")
    print("-" * 60)
    print(f"HDR  (Hazard Detection Rate)   : {hdr:.2f}%")
    print(f"EWP  (Early Warning Precision) : {ewp:.2f}%")
    print(f"WSS  (Weighted Safety Score)   : {wss:.4f}")
    if lat_mean is not None:
        print(f"Latency mean   (danger vids)   : {lat_mean:.3f}s")
        print(f"Latency median (danger vids)   : {lat_median:.3f}s")
        print(f"  (latency = wall_time - video_timestamp; lower is better)")
    else:
        print("Latency: N/A (no danger predictions with latency metrics)")
    print("=" * 60)

    return {
        "model": os.path.basename(pred_path),
        "valid_gt": valid_count,
        "matched": matched,
        "HDR": round(hdr, 2),
        "EWP": round(ewp, 2),
        "WSS": round(wss, 4),
        "latency_mean": round(lat_mean, 3) if lat_mean is not None else None,
        "latency_median": round(lat_median, 3) if lat_median is not None else None,
        "n_danger_detected": hazard_detected,
        "n_latency_samples": len(latencies),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Prediction JSON file path")
    parser.add_argument("--gt", default="anno_truth.json", help="Ground-truth JSON file")
    args = parser.parse_args()

    evaluate(args.pred, args.gt)
