#!/usr/bin/env python
"""
IACD vs Baseline Inference Benchmark
=====================================
Measures: latency, FPS, GPU memory, FLOPs, parameter counts
across multiple batch sizes and datasets.
"""
import sys, time, json, gc
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import numpy as np

# ── Paths ──
YOLO_WEIGHTS = {
    'poppy':    str(project_root / 'runs/detect/outputs/baselines/poppy/yolov11m_run1/weights/best.pt'),
    'visdrone': str(project_root / 'runs/detect/outputs/baselines/visdrone/yolov11m_run1/weights/best.pt'),
}
IACD_CKPTS = {
    'poppy':    str(project_root / 'outputs/ablation/alpha10/poppy/run1/weights/best.pt'),
    'visdrone': str(project_root / 'outputs/ablation/alpha10/visdrone/run1/weights/best.pt'),
}
NC = {'poppy': 1, 'visdrone': 10}
IMG_SIZE = 640
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
WARMUP = 20
REPEATS = 100

from scripts.train_iacd import IACD


def get_gpu_mem_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0


def reset_gpu_mem():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


# ═══════════════════════════════════════════════════════════════
# Benchmark: Baseline YOLO
# ═══════════════════════════════════════════════════════════════
def benchmark_baseline(dataset, batch_sizes=[1, 4, 8, 16]):
    from ultralytics import YOLO
    print(f"\n{'='*60}")
    print(f"BASELINE YOLOv11m — {dataset}")
    print(f"{'='*60}")

    yolo = YOLO(YOLO_WEIGHTS[dataset])
    model = yolo.model.to(DEVICE).eval()

    total_p, train_p, frozen_p = count_params(model)
    print(f"  Parameters: total={total_p/1e6:.2f}M  trainable={train_p/1e6:.2f}M  frozen={frozen_p/1e6:.2f}M")

    results = []
    for bs in batch_sizes:
        dummy = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        reset_gpu_mem()

        # Warmup
        with torch.no_grad():
            for _ in range(WARMUP):
                _ = model(dummy)
        torch.cuda.synchronize()

        # Timed runs
        latencies = []
        for _ in range(REPEATS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(dummy)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

        mem = get_gpu_mem_mb()
        lat = np.array(latencies)
        per_img = lat / bs

        row = {
            'model': 'Baseline YOLOv11m',
            'dataset': dataset,
            'batch_size': bs,
            'total_latency_ms_mean': float(np.mean(lat)),
            'total_latency_ms_std': float(np.std(lat)),
            'per_image_ms_mean': float(np.mean(per_img)),
            'per_image_ms_std': float(np.std(per_img)),
            'per_image_ms_p50': float(np.percentile(per_img, 50)),
            'per_image_ms_p95': float(np.percentile(per_img, 95)),
            'per_image_ms_p99': float(np.percentile(per_img, 99)),
            'fps': float(bs / (np.mean(lat) / 1000)),
            'gpu_mem_peak_mb': float(mem),
        }
        results.append(row)
        print(f"  BS={bs:2d}  latency={np.mean(per_img):.2f}±{np.std(per_img):.2f} ms/img"
              f"  FPS={row['fps']:.1f}  mem={mem:.0f}MB")

    del model, yolo
    reset_gpu_mem()
    return results, total_p


# ═══════════════════════════════════════════════════════════════
# Benchmark: IACD Full Pipeline
# ═══════════════════════════════════════════════════════════════
def benchmark_iacd(dataset, batch_sizes=[1, 4, 8, 16]):
    print(f"\n{'='*60}")
    print(f"IACD (alpha=0.10) — {dataset}")
    print(f"{'='*60}")

    model = IACD(YOLO_WEIGHTS[dataset], n_rounds=2, num_classes=NC[dataset],
                 max_alpha=0.10).to(DEVICE)
    model.load_state_dict(torch.load(IACD_CKPTS[dataset], map_location=DEVICE))
    model.eval()

    total_p, train_p, frozen_p = count_params(model)
    print(f"  Parameters: total={total_p/1e6:.2f}M  trainable={train_p/1e6:.2f}M  frozen={frozen_p/1e6:.2f}M")

    results = []
    for bs in batch_sizes:
        dummy = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        reset_gpu_mem()

        # Warmup
        with torch.no_grad():
            for _ in range(WARMUP):
                _ = model(dummy, compute_loss=False)
        torch.cuda.synchronize()

        # Timed runs — full IACD pipeline (2 rounds hider + attention gates + 2nd pass)
        latencies = []
        for _ in range(REPEATS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(dummy, compute_loss=False)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

        mem = get_gpu_mem_mb()
        lat = np.array(latencies)
        per_img = lat / bs

        row = {
            'model': 'IACD',
            'dataset': dataset,
            'batch_size': bs,
            'total_latency_ms_mean': float(np.mean(lat)),
            'total_latency_ms_std': float(np.std(lat)),
            'per_image_ms_mean': float(np.mean(per_img)),
            'per_image_ms_std': float(np.std(per_img)),
            'per_image_ms_p50': float(np.percentile(per_img, 50)),
            'per_image_ms_p95': float(np.percentile(per_img, 95)),
            'per_image_ms_p99': float(np.percentile(per_img, 99)),
            'fps': float(bs / (np.mean(lat) / 1000)),
            'gpu_mem_peak_mb': float(mem),
        }
        results.append(row)
        print(f"  BS={bs:2d}  latency={np.mean(per_img):.2f}±{np.std(per_img):.2f} ms/img"
              f"  FPS={row['fps']:.1f}  mem={mem:.0f}MB")

    del model
    reset_gpu_mem()
    return results, total_p


# ═══════════════════════════════════════════════════════════════
# Benchmark: IACD component-level breakdown
# ═══════════════════════════════════════════════════════════════
def benchmark_components(dataset):
    print(f"\n{'='*60}")
    print(f"IACD Component Breakdown — {dataset}")
    print(f"{'='*60}")

    model = IACD(YOLO_WEIGHTS[dataset], n_rounds=2, num_classes=NC[dataset],
                 max_alpha=0.10).to(DEVICE)
    model.load_state_dict(torch.load(IACD_CKPTS[dataset], map_location=DEVICE))
    model.eval()

    bs = 1
    dummy = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    N = 50

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy, compute_loss=False)
    torch.cuda.synchronize()

    # --- Component 1: YOLO backbone (feature extraction) ---
    times_backbone = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            features = model._run_yolo(dummy)
        torch.cuda.synchronize()
        times_backbone.append((time.perf_counter() - t0) * 1000)

    # --- Component 2: Feature Projections ---
    P3, P4, P5 = [f.detach() for f in features]
    times_proj = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            p3 = model.proj_p3(P3)
            p4 = model.proj_p4(P4)
            p5 = model.proj_p5(P5)
        torch.cuda.synchronize()
        times_proj.append((time.perf_counter() - t0) * 1000)

    # --- Component 3: Hider (1 round) ---
    p3, p4, p5 = p3.detach(), p4.detach(), p5.detach()
    det_map = torch.zeros(bs, 1, 80, 80, device=DEVICE)
    times_hider = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            hider_out = model.hider({'P3': p3, 'P4': p4, 'P5': p5}, det_map)
        torch.cuda.synchronize()
        times_hider.append((time.perf_counter() - t0) * 1000)

    # --- Component 4: Attention Gates ---
    bmap = hider_out['blind_map'].detach()
    times_gate = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            P3_enh = model.attn_p3(P3, bmap)
            P4_enh = model.attn_p4(P4, bmap)
            P5_enh = model.attn_p5(P5, bmap)
        torch.cuda.synchronize()
        times_gate.append((time.perf_counter() - t0) * 1000)

    # --- Component 5: Detection Head (NMS) ---
    times_det = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model._nms([P3_enh, P4_enh, P5_enh])
        torch.cuda.synchronize()
        times_det.append((time.perf_counter() - t0) * 1000)

    # --- Component 6: Det map generation ---
    R0 = model._nms(features)
    times_detmap = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model._make_det_map(R0, bs, DEVICE)
        torch.cuda.synchronize()
        times_detmap.append((time.perf_counter() - t0) * 1000)

    components = {
        'YOLO Backbone+Neck': times_backbone,
        'Feature Projections': times_proj,
        'Hider (1 round)': times_hider,
        'Det Map Generator': times_detmap,
        'Attention Gates (×3)': times_gate,
        'Detection Head + NMS': times_det,
    }

    comp_results = []
    total_est = 0
    for name, t_list in components.items():
        mean_t = np.mean(t_list)
        total_est += mean_t
        row = {
            'component': name,
            'dataset': dataset,
            'mean_ms': float(mean_t),
            'std_ms': float(np.std(t_list)),
            'p50_ms': float(np.percentile(t_list, 50)),
        }
        comp_results.append(row)
        print(f"  {name:28s}  {mean_t:7.2f} ± {np.std(t_list):.2f} ms")

    print(f"  {'Sum (estimated)':28s}  {total_est:7.2f} ms")
    print(f"  Note: IACD full pipeline = Backbone + Proj + 2×(DetMap+Hider) + Gates + 2×DetHead")

    del model
    reset_gpu_mem()
    return comp_results


# ═══════════════════════════════════════════════════════════════
# Benchmark: Hook-based inference (model.val() style)
# ═══════════════════════════════════════════════════════════════
def benchmark_hook_inference(dataset, batch_sizes=[1, 4, 8, 16]):
    """Benchmark IACD in hook mode (how it's actually evaluated with model.val())."""
    print(f"\n{'='*60}")
    print(f"IACD Hook-Based Inference — {dataset}")
    print(f"{'='*60}")

    model = IACD(YOLO_WEIGHTS[dataset], n_rounds=2, num_classes=NC[dataset],
                 max_alpha=0.10).to(DEVICE)
    model.load_state_dict(torch.load(IACD_CKPTS[dataset], map_location=DEVICE))
    model.eval()

    # Install hooks with uniform blind map (B=0.3), same as paper evaluation
    bmap = torch.ones(1, 1, 80, 80, device=DEVICE) * 0.3
    model.install_hooks(bmap)

    yolo_model = model.yolo_model.eval()

    results = []
    for bs in batch_sizes:
        dummy = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        reset_gpu_mem()

        # Warmup
        with torch.no_grad():
            for _ in range(WARMUP):
                _ = yolo_model(dummy)
        torch.cuda.synchronize()

        # Timed runs
        latencies = []
        for _ in range(REPEATS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = yolo_model(dummy)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

        mem = get_gpu_mem_mb()
        lat = np.array(latencies)
        per_img = lat / bs

        row = {
            'model': 'IACD (hook mode)',
            'dataset': dataset,
            'batch_size': bs,
            'total_latency_ms_mean': float(np.mean(lat)),
            'total_latency_ms_std': float(np.std(lat)),
            'per_image_ms_mean': float(np.mean(per_img)),
            'per_image_ms_std': float(np.std(per_img)),
            'per_image_ms_p50': float(np.percentile(per_img, 50)),
            'per_image_ms_p95': float(np.percentile(per_img, 95)),
            'per_image_ms_p99': float(np.percentile(per_img, 99)),
            'fps': float(bs / (np.mean(lat) / 1000)),
            'gpu_mem_peak_mb': float(mem),
        }
        results.append(row)
        print(f"  BS={bs:2d}  latency={np.mean(per_img):.2f}±{np.std(per_img):.2f} ms/img"
              f"  FPS={row['fps']:.1f}  mem={mem:.0f}MB")

    model.remove_hooks()
    del model
    reset_gpu_mem()
    return results


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print(f"Benchmark started: {datetime.now().isoformat()}")
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Warmup={WARMUP}, Repeats={REPEATS}, ImgSize={IMG_SIZE}")

    batch_sizes = [1, 4, 8, 16]
    all_results = []
    param_info = {}

    for ds in ['poppy', 'visdrone']:
        # 1. Baseline
        bl_res, bl_params = benchmark_baseline(ds, batch_sizes)
        all_results.extend(bl_res)
        param_info[f'baseline_{ds}'] = bl_params

        # 2. IACD full pipeline
        iacd_res, iacd_params = benchmark_iacd(ds, batch_sizes)
        all_results.extend(iacd_res)
        param_info[f'iacd_{ds}'] = iacd_params

        # 3. IACD hook mode (actual eval mode)
        hook_res = benchmark_hook_inference(ds, batch_sizes)
        all_results.extend(hook_res)

        # 4. Component breakdown (BS=1 only)
        comp_res = benchmark_components(ds)
        # Save separately
        all_results.extend([{**r, 'model': f'component_{r["component"]}'} for r in comp_res])

    # ── Summary ──
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    for ds in ['poppy', 'visdrone']:
        print(f"\n  {ds.upper()} (BS=1):")
        for r in all_results:
            if r['dataset'] == ds and r.get('batch_size') == 1 and 'component' not in r.get('model', ''):
                print(f"    {r['model']:25s}  {r['per_image_ms_mean']:7.2f} ms/img  FPS={r['fps']:6.1f}  mem={r['gpu_mem_peak_mb']:.0f}MB")

        # Overhead
        bl = [r for r in all_results if r['dataset'] == ds and r.get('batch_size') == 1 and r['model'] == 'Baseline YOLOv11m']
        iacd = [r for r in all_results if r['dataset'] == ds and r.get('batch_size') == 1 and r['model'] == 'IACD']
        hook = [r for r in all_results if r['dataset'] == ds and r.get('batch_size') == 1 and r['model'] == 'IACD (hook mode)']
        if bl and iacd:
            overhead_full = iacd[0]['per_image_ms_mean'] / bl[0]['per_image_ms_mean']
            print(f"    IACD full overhead: {overhead_full:.2f}x")
        if bl and hook:
            overhead_hook = hook[0]['per_image_ms_mean'] / bl[0]['per_image_ms_mean']
            print(f"    IACD hook overhead: {overhead_hook:.2f}x")

    # ── Save ──
    out = {
        'timestamp': datetime.now().isoformat(),
        'device': str(DEVICE),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
        'warmup': WARMUP,
        'repeats': REPEATS,
        'img_size': IMG_SIZE,
        'param_info': param_info,
        'results': all_results,
    }
    out_path = project_root / 'outputs' / 'benchmark_inference.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")
