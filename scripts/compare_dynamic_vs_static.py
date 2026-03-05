#!/usr/bin/env python
"""
Compare dynamic Hider blind maps vs static uniform B=0.3
on per-image basis, stratified by difficulty.
"""
import sys, json, gc
from pathlib import Path
from collections import defaultdict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
import numpy as np
from torchvision.ops import box_iou

from scripts.train_iacd import IACD

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 640
CONF = 0.25
IOU_THRESH = 0.5

YOLO_WEIGHTS = {
    'poppy':    str(project_root / 'runs/detect/outputs/baselines/poppy/yolov11m_run1/weights/best.pt'),
    'visdrone': str(project_root / 'runs/detect/outputs/baselines/visdrone/yolov11m_run1/weights/best.pt'),
}
IACD_CKPTS = {
    'poppy':    str(project_root / 'outputs/ablation/alpha10/poppy/run1/weights/best.pt'),
    'visdrone': str(project_root / 'outputs/ablation/alpha10/visdrone/run1/weights/best.pt'),
}
DATA_ROOTS = {
    'poppy':    project_root / 'experiment/data/poppy_unified',
    'visdrone': project_root / 'experiment/data/VisDrone',
}
NC = {'poppy': 1, 'visdrone': 10}

import cv2


def load_test_data(dataset):
    """Load test images and labels."""
    root = DATA_ROOTS[dataset]
    if dataset == 'poppy':
        img_dir = root / 'test/images'
        lbl_dir = root / 'test/labels'
    else:
        img_dir = root / 'test/images'
        lbl_dir = root / 'test/labels'

    imgs = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
    data = []
    for ip in imgs:
        lp = lbl_dir / (ip.stem + '.txt')
        boxes = []
        if lp.exists():
            with open(lp) as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) < 5:
                        continue
                    cx, cy, bw, bh = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                    x1 = (cx - bw/2) * IMG_SIZE
                    y1 = (cy - bh/2) * IMG_SIZE
                    x2 = (cx + bw/2) * IMG_SIZE
                    y2 = (cy + bh/2) * IMG_SIZE
                    boxes.append([x1, y1, x2, y2])
        if len(boxes) > 0:
            data.append({'path': ip, 'gt': torch.tensor(boxes, dtype=torch.float32)})
    return data


def img_to_tensor(path):
    img = cv2.imread(str(path))
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    return t.unsqueeze(0).to(DEVICE)


def count_fn(gt_boxes, det_tensor, iou_thresh=IOU_THRESH):
    """Count false negatives."""
    if gt_boxes.shape[0] == 0:
        return 0, 0
    n_gt = gt_boxes.shape[0]
    if det_tensor.shape[0] == 0:
        return n_gt, n_gt
    det_boxes = det_tensor[:, :4].clamp(0, IMG_SIZE)
    iou = box_iou(gt_boxes.to(det_boxes.device), det_boxes)
    matched = (iou.max(dim=1).values >= iou_thresh).sum().item()
    return n_gt, n_gt - matched


def compute_per_image_ap(gt_boxes, det_tensor, iou_thresh=IOU_THRESH):
    """Simple per-image detection rate (TP / GT count)."""
    if gt_boxes.shape[0] == 0:
        return 1.0, 0, 0
    n_gt = gt_boxes.shape[0]
    if det_tensor.shape[0] == 0:
        return 0.0, n_gt, n_gt
    det_boxes = det_tensor[:, :4].clamp(0, IMG_SIZE)
    iou = box_iou(gt_boxes.to(det_boxes.device), det_boxes)
    matched = (iou.max(dim=1).values >= iou_thresh).sum().item()
    fn = n_gt - matched
    recall = matched / n_gt
    return recall, n_gt, fn


def run_comparison(dataset, max_images=None):
    print(f"\n{'='*70}")
    print(f"Dynamic vs Static Comparison — {dataset}")
    print(f"{'='*70}")

    # Load model
    model = IACD(YOLO_WEIGHTS[dataset], n_rounds=2, num_classes=NC[dataset],
                 max_alpha=0.10).to(DEVICE)
    model.load_state_dict(torch.load(IACD_CKPTS[dataset], map_location=DEVICE))
    model.eval()

    # Load test data
    data = load_test_data(dataset)
    if max_images:
        data = data[:max_images]
    print(f"  Test images: {len(data)}")

    results = []

    for idx, sample in enumerate(data):
        img_t = img_to_tensor(sample['path'])
        gt = sample['gt']

        with torch.no_grad():
            # 1) Baseline: no gates (zero blind map)
            features = model._run_yolo(img_t)
            R_baseline = model._nms(features, conf_thresh=CONF)
            bl_dets = R_baseline[0]

            # 2) Static B=0.3 (hook mode equivalent)
            static_bmap = torch.ones(1, 1, 80, 80, device=DEVICE) * 0.3
            P3, P4, P5 = [f.detach() for f in features]
            P3_s = model.attn_p3(P3, static_bmap)
            P4_s = model.attn_p4(P4, static_bmap)
            P5_s = model.attn_p5(P5, static_bmap)
            R_static = model._nms([P3_s, P4_s, P5_s], conf_thresh=CONF)
            static_dets = R_static[0]

            # 3) Dynamic Hider (full pipeline)
            p3 = model.proj_p3(P3)
            p4 = model.proj_p4(P4)
            p5 = model.proj_p5(P5)

            # Round 1
            det_map1 = model._make_det_map(R_baseline, 1, DEVICE)
            h1 = model.hider({'P3': p3, 'P4': p4, 'P5': p5}, det_map1)
            # Round 2
            det_map2 = model._make_det_map(R_baseline, 1, DEVICE)
            h2 = model.hider({'P3': p3, 'P4': p4, 'P5': p5}, det_map2)
            dynamic_bmap = h2['blind_map']

            P3_d = model.attn_p3(P3, dynamic_bmap)
            P4_d = model.attn_p4(P4, dynamic_bmap)
            P5_d = model.attn_p5(P5, dynamic_bmap)
            R_dynamic = model._nms([P3_d, P4_d, P5_d], conf_thresh=CONF)
            dynamic_dets = R_dynamic[0]

        # Compute metrics
        bl_recall, n_gt, bl_fn = compute_per_image_ap(gt, bl_dets)
        st_recall, _, st_fn = compute_per_image_ap(gt, static_dets)
        dy_recall, _, dy_fn = compute_per_image_ap(gt, dynamic_dets)

        # Blind map stats
        bmap_mean = dynamic_bmap.mean().item()
        bmap_max = dynamic_bmap.max().item()
        bmap_std = dynamic_bmap.std().item()

        results.append({
            'image': sample['path'].name,
            'n_gt': n_gt,
            'baseline_fn': bl_fn,
            'baseline_recall': bl_recall,
            'baseline_n_det': bl_dets.shape[0],
            'static_fn': st_fn,
            'static_recall': st_recall,
            'static_n_det': static_dets.shape[0],
            'dynamic_fn': dy_fn,
            'dynamic_recall': dy_recall,
            'dynamic_n_det': dynamic_dets.shape[0],
            'dynamic_better': dy_fn < st_fn,
            'static_better': st_fn < dy_fn,
            'same': dy_fn == st_fn,
            'bmap_mean': bmap_mean,
            'bmap_max': bmap_max,
            'bmap_std': bmap_std,
        })

        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx+1}/{len(data)}...")

    # ── Analysis ──
    print(f"\n  --- Overall ({len(results)} images) ---")
    total_bl_fn = sum(r['baseline_fn'] for r in results)
    total_st_fn = sum(r['static_fn'] for r in results)
    total_dy_fn = sum(r['dynamic_fn'] for r in results)
    total_gt = sum(r['n_gt'] for r in results)

    print(f"  Total GT: {total_gt}")
    print(f"  Baseline FN:     {total_bl_fn} (recall={1-total_bl_fn/total_gt:.4f})")
    print(f"  Static B=0.3 FN: {total_st_fn} (recall={1-total_st_fn/total_gt:.4f})")
    print(f"  Dynamic Hider FN:{total_dy_fn} (recall={1-total_dy_fn/total_gt:.4f})")

    n_dyn_better = sum(1 for r in results if r['dynamic_better'])
    n_sta_better = sum(1 for r in results if r['static_better'])
    n_same = sum(1 for r in results if r['same'])
    print(f"\n  Dynamic better: {n_dyn_better} images")
    print(f"  Static better:  {n_sta_better} images")
    print(f"  Same:           {n_same} images")

    # ── Stratify by difficulty ──
    # Difficulty = baseline FN rate (higher = harder)
    easy = [r for r in results if r['baseline_fn'] == 0]
    medium = [r for r in results if 0 < r['baseline_fn'] <= 2]
    hard = [r for r in results if r['baseline_fn'] > 2]

    print(f"\n  --- Stratified by Baseline FN count ---")
    for label, group in [('Easy (0 FN)', easy), ('Medium (1-2 FN)', medium), ('Hard (3+ FN)', hard)]:
        if not group:
            print(f"  {label}: no images")
            continue
        g_gt = sum(r['n_gt'] for r in group)
        g_bl = sum(r['baseline_fn'] for r in group)
        g_st = sum(r['static_fn'] for r in group)
        g_dy = sum(r['dynamic_fn'] for r in group)
        g_db = sum(1 for r in group if r['dynamic_better'])
        g_sb = sum(1 for r in group if r['static_better'])
        g_sm = sum(1 for r in group if r['same'])
        print(f"  {label} ({len(group)} imgs, {g_gt} GT):")
        print(f"    Baseline FN={g_bl}  Static FN={g_st}  Dynamic FN={g_dy}")
        print(f"    Dynamic wins={g_db}  Static wins={g_sb}  Tie={g_sm}")
        if g_bl > 0:
            st_recov = g_bl - g_st
            dy_recov = g_bl - g_dy
            print(f"    FN recovered: static={st_recov} dynamic={dy_recov} (delta={dy_recov-st_recov})")

    # ── Top examples where dynamic is better ──
    dyn_wins = [r for r in results if r['dynamic_fn'] < r['static_fn']]
    dyn_wins.sort(key=lambda r: r['static_fn'] - r['dynamic_fn'], reverse=True)
    if dyn_wins:
        print(f"\n  --- Top images where Dynamic Hider wins ---")
        for r in dyn_wins[:10]:
            print(f"    {r['image'][:50]:50s}  GT={r['n_gt']:2d}  "
                  f"BL_FN={r['baseline_fn']}  Static_FN={r['static_fn']}  Dynamic_FN={r['dynamic_fn']}  "
                  f"bmap_mean={r['bmap_mean']:.3f}")

    # ── Top examples where static is better ──
    sta_wins = [r for r in results if r['static_fn'] < r['dynamic_fn']]
    sta_wins.sort(key=lambda r: r['dynamic_fn'] - r['static_fn'], reverse=True)
    if sta_wins:
        print(f"\n  --- Top images where Static B=0.3 wins ---")
        for r in sta_wins[:10]:
            print(f"    {r['image'][:50]:50s}  GT={r['n_gt']:2d}  "
                  f"BL_FN={r['baseline_fn']}  Static_FN={r['static_fn']}  Dynamic_FN={r['dynamic_fn']}  "
                  f"bmap_mean={r['bmap_mean']:.3f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    all_results = {}
    for ds in ['poppy', 'visdrone']:
        all_results[ds] = run_comparison(ds)

    # Save
    out_path = project_root / 'outputs' / 'dynamic_vs_static.json'
    serializable = {}
    for ds, res in all_results.items():
        serializable[ds] = res
    with open(out_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {out_path}")
