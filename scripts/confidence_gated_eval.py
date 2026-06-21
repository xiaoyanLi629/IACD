#!/usr/bin/env python3
"""
Confidence-gated IACD evaluation: selective Hider activation by first-pass confidence.

For each VisDrone test image, records:
  - baseline (frozen YOLO) max confidence and FN count
  - full IACD (dynamic Hider) FN count

Post-process for various τ thresholds: simulate
'invoke Hider only when first-pass max-conf < τ' and report:
  - trigger rate (% images that activate Hider)
  - recall and FN count under gated mode
  - estimated avg per-image latency / FPS
    (baseline = 13.23 ms, full IACD = 21.16 ms, from
     outputs/benchmark_inference.json batch=1 measurements)
"""
import sys, json
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from torchvision.ops import box_iou

from scripts.train_iacd import IACD
from scripts.compare_dynamic_vs_static import (
    DEVICE, IMG_SIZE, CONF, IOU_THRESH,
    YOLO_WEIGHTS, IACD_CKPTS, NC,
    load_test_data, img_to_tensor, compute_per_image_ap,
)

# Latency constants from outputs/benchmark_inference.json (VisDrone, batch=1)
LATENCY_BASELINE_MS = 13.23
LATENCY_FULL_IACD_MS = 21.16


def evaluate_visdrone(out_path):
    dataset = 'visdrone'
    print(f"Loading IACD model for {dataset}...")
    model = IACD(YOLO_WEIGHTS[dataset], n_rounds=2, num_classes=NC[dataset],
                 max_alpha=0.10).to(DEVICE)
    state = torch.load(IACD_CKPTS[dataset], map_location=DEVICE, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint {IACD_CKPTS[dataset]}")

    data = load_test_data(dataset)
    print(f"Test images: {len(data)}")

    rows = []
    for idx, sample in enumerate(data):
        img_t = img_to_tensor(sample['path'])
        gt = sample['gt']

        with torch.no_grad():
            features = model._run_yolo(img_t)
            R_baseline = model._nms(features, conf_thresh=CONF)
            bl_dets = R_baseline[0]
            max_conf = float(bl_dets[:, 4].max().item()) if bl_dets.shape[0] > 0 else 0.0

            # full dynamic IACD
            P3, P4, P5 = [f.detach() for f in features]
            p3 = model.proj_p3(P3); p4 = model.proj_p4(P4); p5 = model.proj_p5(P5)
            det_map1 = model._make_det_map(R_baseline, 1, DEVICE)
            h1 = model.hider({'P3': p3, 'P4': p4, 'P5': p5}, det_map1)
            det_map2 = model._make_det_map(R_baseline, 1, DEVICE)
            h2 = model.hider({'P3': p3, 'P4': p4, 'P5': p5}, det_map2)
            bmap = h2['blind_map']
            P3d = model.attn_p3(P3, bmap); P4d = model.attn_p4(P4, bmap); P5d = model.attn_p5(P5, bmap)
            R_dyn = model._nms([P3d, P4d, P5d], conf_thresh=CONF)
            dy_dets = R_dyn[0]

        _, n_gt, bl_fn = compute_per_image_ap(gt, bl_dets)
        _, _, dy_fn = compute_per_image_ap(gt, dy_dets)

        rows.append({
            'image': sample['path'].name,
            'n_gt': int(n_gt),
            'max_conf': max_conf,
            'baseline_fn': int(bl_fn),
            'dynamic_fn': int(dy_fn),
        })

        if (idx + 1) % 200 == 0:
            print(f"  processed {idx+1}/{len(data)}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'dataset': dataset,
            'n_images': len(rows),
            'latency_baseline_ms': LATENCY_BASELINE_MS,
            'latency_full_iacd_ms': LATENCY_FULL_IACD_MS,
            'rows': rows,
        }, f, indent=2)
    print(f"Saved to {out_path}")
    return rows


def analyse(rows):
    n = len(rows)
    total_gt = sum(r['n_gt'] for r in rows)
    bl_fn_total = sum(r['baseline_fn'] for r in rows)
    dy_fn_total = sum(r['dynamic_fn'] for r in rows)

    bl_recall = 1 - bl_fn_total / total_gt
    dy_recall = 1 - dy_fn_total / total_gt
    full_gain_fn = bl_fn_total - dy_fn_total

    print(f"\n=== Overall (n={n}, GT={total_gt}) ===")
    print(f"  Baseline    : FN={bl_fn_total}  recall={bl_recall:.4f}")
    print(f"  Full IACD   : FN={dy_fn_total}  recall={dy_recall:.4f}")
    print(f"  Full gain   : {full_gain_fn} GT recovered ({full_gain_fn/total_gt*100:.2f} pp recall)")

    print(f"\n=== Confidence-gated Pareto ===")
    print(f"  τ    Trigger%  FN     Recall   GainPreserve   Avg-ms   FPS")
    for tau in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        triggered = [r for r in rows if r['max_conf'] < tau]
        n_trig = len(triggered)
        trig_rate = n_trig / n
        # Gated FN: low-conf use dynamic, high-conf use baseline
        gated_fn = sum(r['dynamic_fn'] if r['max_conf'] < tau else r['baseline_fn'] for r in rows)
        gated_recall = 1 - gated_fn / total_gt
        gained = bl_fn_total - gated_fn
        gain_pres = gained / full_gain_fn if full_gain_fn > 0 else 0
        avg_ms = (1 - trig_rate) * LATENCY_BASELINE_MS + trig_rate * LATENCY_FULL_IACD_MS
        fps = 1000.0 / avg_ms
        print(f"  {tau:.2f}  {trig_rate*100:5.1f}%   {gated_fn:5d}  {gated_recall:.4f}   {gain_pres*100:5.1f}%        {avg_ms:5.2f}   {fps:5.1f}")


if __name__ == '__main__':
    out = '/autodl-fs/data/poppy/outputs/confidence_gated_visdrone.json'
    if Path(out).exists():
        print(f"Loading existing results from {out}...")
        rows = json.load(open(out))['rows']
    else:
        rows = evaluate_visdrone(out)
    analyse(rows)
