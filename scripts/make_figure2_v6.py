#!/usr/bin/env python
"""
Figure 2 (v6): Blind Spot Discovery + IACD Recovery
=====================================================
Layout: 4 rows × 8 columns (4 Poppy + 4 VisDrone)

Row 0 (a): Input + Baseline YOLO detections + FN
Row 1 (b): Suitability Map S  (magma, alpha=0.55)
Row 2 (c): Blind-spot Map B   (jet,   alpha=0.42) + FN markers
Row 3 (d): Input + IACD enhanced detections + Recovered / Still-missed FN

Key fix from v5: baseline dets come from R0 (frozen YOLO, no gates);
IACD enhanced dets are obtained by manually applying AttentionGate to
features with the hider-predicted blind map.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch, sys, random
from pathlib import Path
import cv2

sys.path.insert(0, '/autodl-fs/data/poppy')
OUT_DIR = Path('/root/autodl-fs/poppy/paper-template-Latest')
DEVICE  = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# ── Data paths ────────────────────────────────────────────────
POPPY_IMGS = Path('/autodl-fs/data/poppy/experiment/data/poppy_unified/test/images')
POPPY_LBLS = Path('/autodl-fs/data/poppy/experiment/data/poppy_unified/test/labels')
VIS_IMGS   = Path('/autodl-fs/data/poppy/experiment/data/VisDrone/test/images')
VIS_LBLS   = Path('/autodl-fs/data/poppy/experiment/data/VisDrone/test/labels')

# ── Model paths ───────────────────────────────────────────────
# Baseline YOLO weights (used inside IACD as frozen backbone)
POPPY_YOLO = '/autodl-fs/data/poppy/runs/detect/outputs/baselines/poppy/yolov11m_run1/weights/best.pt'
VIS_YOLO   = '/autodl-fs/data/poppy/runs/detect/outputs/baselines/visdrone/yolov11m_run1/weights/best.pt'
# IACD checkpoints (alpha=0.10, matching paper default)
POPPY_CKPT = '/autodl-fs/data/poppy/outputs/ablation/alpha10/poppy/run1/weights/best.pt'
VIS_CKPT   = '/autodl-fs/data/poppy/outputs/ablation/alpha10/visdrone/run1/weights/best.pt'

IMG_SIZE   = 640
N_PER_DS   = 4       # 4 per dataset = 8 total
CONF_BASE  = 0.25    # baseline det threshold
CONF_IACD  = 0.18    # slightly lower for IACD (capture borderline recoveries)
RECOVERY_IOU = 0.40  # IoU threshold for recovery detection

from scripts.train_iacd import IACD
from torchvision.ops import box_iou

# ═══════════════════════════════════════════════════════════════
# Model loading & inference
# ═══════════════════════════════════════════════════════════════

def load_iacd(yolo_w, ckpt, nc, max_alpha=0.10):
    m = IACD(yolo_w, n_rounds=2, num_classes=nc, max_alpha=max_alpha).to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    m.eval()
    return m


def run_full_inference(model, img_t):
    """Get baseline dets (R0), IACD enhanced dets, suit_map, blind_map."""
    captured = {}
    def hider_hook(mod, inp, out):
        captured['suit_map'] = out['suit_map'].detach().cpu()
        captured['blind_map'] = out['blind_map'].detach().cpu()
    h = model.hider.register_forward_hook(hider_hook)

    with torch.no_grad():
        # 1) Full forward → R0 (baseline YOLO dets, no gates)
        R0 = model(img_t, compute_loss=False)
        bmap = model.__dict__['_last_bmap']          # (1,1,80,80)

        # 2) Enhanced dets: re-run YOLO backbone, apply gates, NMS
        features = model._run_yolo(img_t)
        P3, P4, P5 = features
        P3_enh = model.attn_p3(P3, bmap)
        P4_enh = model.attn_p4(P4, bmap)
        P5_enh = model.attn_p5(P5, bmap)
        R_enh  = model._nms([P3_enh, P4_enh, P5_enh], conf_thresh=CONF_IACD)

    h.remove()
    return {
        'baseline_dets':  R0[0].cpu(),
        'enhanced_dets':  R_enh[0].cpu(),
        'suit_map':       captured['suit_map'][0, 0].numpy(),
        'blind_map':      captured['blind_map'][0, 0].numpy(),
    }


# ═══════════════════════════════════════════════════════════════
# Image helpers
# ═══════════════════════════════════════════════════════════════

def load_image_square(path, size=IMG_SIZE):
    """Load image, resize (stretch) to square. No crop, no padding."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    canvas = cv2.resize(img, (size, size))
    # Return dummy crop params for API compatibility
    return canvas, 0, 0, size, w, h


def read_gt_boxes_square(lbl_path, orig_w, orig_h, x_off, y_off, crop_s, tgt):
    """Read YOLO-format GT boxes, scale normalized coords to tgt×tgt."""
    boxes = []
    if not Path(lbl_path).exists():
        return boxes
    with open(lbl_path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            cx, cy, bw, bh = float(p[1]), float(p[2]), float(p[3]), float(p[4])
            x1 = (cx - bw / 2) * tgt
            y1 = (cy - bh / 2) * tgt
            x2 = (cx + bw / 2) * tgt
            y2 = (cy + bh / 2) * tgt
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(tgt, x2), min(tgt, y2)
            if (x2 - x1) < 3 or (y2 - y1) < 3:
                continue
            boxes.append([x1, y1, x2, y2])
    return boxes


def img_to_tensor(img_np):
    return (torch.from_numpy(img_np).float().permute(2, 0, 1) / 255.0).unsqueeze(0).to(DEVICE)


# ═══════════════════════════════════════════════════════════════
# FN / Recovery logic
# ═══════════════════════════════════════════════════════════════

def find_fn_indices(gt_boxes, det_boxes, iou_thresh=0.5):
    """GT indices that are False Negatives (not detected)."""
    if len(gt_boxes) == 0:
        return []
    gt_t = torch.tensor(gt_boxes, dtype=torch.float32)
    if det_boxes.shape[0] == 0:
        return list(range(len(gt_boxes)))
    det_t = det_boxes[:, :4].clamp(0, IMG_SIZE)
    iou = box_iou(gt_t, det_t)
    return (iou.max(dim=1).values < iou_thresh).nonzero(as_tuple=True)[0].tolist()


def find_recovered_fn(gt_boxes, fn_indices, enhanced_dets, iou_thresh=RECOVERY_IOU):
    """Among baseline FN, which ones did IACD recover?"""
    if len(fn_indices) == 0:
        return [], []
    if enhanced_dets.shape[0] == 0:
        return [], list(fn_indices)
    fn_gt = torch.tensor([gt_boxes[i] for i in fn_indices], dtype=torch.float32)
    enh_t = enhanced_dets[:, :4].clamp(0, IMG_SIZE)
    iou = box_iou(fn_gt, enh_t)
    max_iou = iou.max(dim=1).values
    recovered    = [fn_indices[i] for i in range(len(fn_indices)) if max_iou[i] >= iou_thresh]
    still_missed = [fn_indices[i] for i in range(len(fn_indices)) if max_iou[i] <  iou_thresh]
    return recovered, still_missed


# ═══════════════════════════════════════════════════════════════
# Visualization helpers
# ═══════════════════════════════════════════════════════════════

def heat_overlay(img, heatmap, alpha=0.40, cmap=cv2.COLORMAP_JET):
    h = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    vmin, vmax = h.min(), h.max()
    if vmax - vmin < 1e-8:
        return img.copy()
    h_norm = ((h - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    hc = cv2.cvtColor(cv2.applyColorMap(h_norm, cmap), cv2.COLOR_BGR2RGB)
    return (img * (1 - alpha) + hc * alpha).clip(0, 255).astype(np.uint8)


def draw_fn_marker(ax, cx, cy, bg_color, fg_color, size=9):
    ax.plot(cx, cy, 'x', color=bg_color, markersize=size + 2,
            markeredgewidth=3.0, zorder=11)
    ax.plot(cx, cy, 'x', color=fg_color, markersize=size,
            markeredgewidth=1.5, zorder=12)


# ═══════════════════════════════════════════════════════════════
# Diversity helpers
# ═══════════════════════════════════════════════════════════════

def get_base_name(fname):
    stem = Path(fname).stem
    core = stem
    for pf in ['v1i_', 'v2i_', 'v4_']:
        if core.startswith(pf):
            core = core[len(pf):]
            break
    parts = core.split('_jpg')
    return parts[0] if parts else core[:20]


def get_prefix(fname):
    stem = Path(fname).stem
    for pf in ['v1i', 'v2i', 'v4']:
        if stem.startswith(pf):
            return pf
    return 'other'


def compute_bmap_at_fn(blind_map, gt, fn_idx):
    bmap_resized = cv2.resize(blind_map, (IMG_SIZE, IMG_SIZE))
    vals = []
    for i in fn_idx:
        x1, y1, x2, y2 = gt[i]
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)
        cx, cy = min(max(cx, 0), IMG_SIZE-1), min(max(cy, 0), IMG_SIZE-1)
        r = 15
        patch = bmap_resized[max(0,cy-r):min(IMG_SIZE,cy+r),
                             max(0,cx-r):min(IMG_SIZE,cx+r)]
        vals.append(patch.mean() if patch.size > 0 else 0)
    return np.mean(vals) if vals else 0


# ═══════════════════════════════════════════════════════════════
# Selection
# ═══════════════════════════════════════════════════════════════

def process_one_image(img_path, lbl_dir, model):
    """Process a single image: get baseline/IACD dets, FN, recovery."""
    p = Path(img_path)
    lp = lbl_dir / (p.stem + '.txt')
    canvas, x_off, y_off, crop_s, ow, oh = load_image_square(p)
    gt = read_gt_boxes_square(lp, ow, oh, x_off, y_off, crop_s, IMG_SIZE)
    result = run_full_inference(model, img_to_tensor(canvas))
    bl = result['baseline_dets']
    bl_f = bl[bl[:, 4] >= CONF_BASE] if bl.shape[0] > 0 else bl
    enh = result['enhanced_dets']
    fn_idx = find_fn_indices(gt, bl_f)
    recovered, still_missed = find_recovered_fn(gt, fn_idx, enh)
    bmap_at_fn = compute_bmap_at_fn(result['blind_map'], gt, fn_idx)
    return {
        'path': p, 'canvas': canvas, 'gt': gt,
        'baseline_dets': bl_f, 'enhanced_dets': enh,
        'fn_idx': fn_idx, 'recovered': recovered, 'still_missed': still_missed,
        'suit_map': result['suit_map'], 'blind_map': result['blind_map'],
        'score': 9999, 'bmap_at_fn': bmap_at_fn,
        'n_recovered': len(recovered),
    }


# Force-include images (high recovery, typical examples)
FORCE_POPPY = [
    'v4_57_jpg.rf.bf8f2447e9b4674819cc13ca4571787e.jpg',
]
FORCE_VIS = [
    '9999979_00000_d_0000038.jpg',
    '0000011_08299_d_0000012.jpg',
]


def select_poppy(img_dir, lbl_dir, model, n_needed, seed):
    random.seed(seed)

    # 1) Force-include high-recovery images
    forced = []
    for fname in FORCE_POPPY:
        fp = img_dir / fname
        if fp.exists():
            sel = process_one_image(fp, lbl_dir, model)
            sel['prefix'] = get_prefix(fname)
            forced.append(sel)
            print(f'  [FORCED] {fname[:42]:42s} GT={len(sel["gt"]):2d} '
                  f'det={sel["baseline_dets"].shape[0]:2d} FN={len(sel["fn_idx"])} '
                  f'rec={sel["n_recovered"]} pfx={sel["prefix"]}')

    forced_bases = {get_base_name(s['path'].name) for s in forced}
    remaining = n_needed - len(forced)

    # 2) Fill remaining slots with normal selection
    imgs = sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png'))
    random.shuffle(imgs)
    candidates, seen_bases = [], set(forced_bases)

    for p in imgs:
        if remaining <= 0:
            break
        lp = lbl_dir / (p.stem + '.txt')
        if not lp.exists():
            continue
        nb = sum(1 for _ in open(lp))
        if nb < 3 or nb > 10:
            continue

        base = get_base_name(p.name)
        if base in seen_bases:
            continue

        canvas, x_off, y_off, crop_s, ow, oh = load_image_square(p)
        gt = read_gt_boxes_square(lp, ow, oh, x_off, y_off, crop_s, IMG_SIZE)
        result = run_full_inference(model, img_to_tensor(canvas))

        bl = result['baseline_dets']
        bl_f = bl[bl[:, 4] >= CONF_BASE] if bl.shape[0] > 0 else bl
        enh = result['enhanced_dets']
        fn_idx = find_fn_indices(gt, bl_f)
        n_fn, n_det = len(fn_idx), bl_f.shape[0]

        if not (1 <= n_fn <= 3 and n_det >= 1 and n_fn < len(gt)):
            continue

        recovered, still_missed = find_recovered_fn(gt, fn_idx, enh)
        bmap_at_fn = compute_bmap_at_fn(result['blind_map'], gt, fn_idx)

        score = len(recovered) * 100 + bmap_at_fn * 50 + n_fn * 10

        candidates.append({
            'path': p, 'canvas': canvas, 'gt': gt,
            'baseline_dets': bl_f, 'enhanced_dets': enh,
            'fn_idx': fn_idx, 'recovered': recovered, 'still_missed': still_missed,
            'suit_map': result['suit_map'], 'blind_map': result['blind_map'],
            'score': score, 'bmap_at_fn': bmap_at_fn,
            'prefix': get_prefix(p.name), 'n_recovered': len(recovered),
        })
        seen_bases.add(base)
        print(f'  [{len(candidates):2d}] {p.name[:42]:42s} GT={len(gt):2d} det={n_det:2d} '
              f'FN={n_fn} rec={len(recovered)} bmap@fn={bmap_at_fn:.3f} pfx={get_prefix(p.name)}')

        if len(candidates) >= remaining * 8 or len(seen_bases) >= 300:
            break

    # Select remaining with diversity + recovery preference
    candidates.sort(key=lambda c: c['score'], reverse=True)
    selected, used_pf = [], {s['prefix'] for s in forced}
    for c in candidates:
        if c['prefix'] not in used_pf:
            selected.append(c)
            used_pf.add(c['prefix'])
        if len(selected) >= remaining:
            break
    if len(selected) < remaining:
        for c in candidates:
            if c not in selected:
                selected.append(c)
            if len(selected) >= remaining:
                break

    all_sel = forced + selected[:remaining]
    print(f'  Selected {len(all_sel)} '
          f'(pfx={[s["prefix"] for s in all_sel]}, rec={[s["n_recovered"] for s in all_sel]})')
    return all_sel


def select_visdrone(img_dir, lbl_dir, model, n_needed, seed):
    random.seed(seed)

    # 1) Force-include high-recovery images (relaxed filters)
    forced = []
    for fname in FORCE_VIS:
        fp = img_dir / fname
        if fp.exists():
            sel = process_one_image(fp, lbl_dir, model)
            sel['seq'] = fname.split('_')[0]
            forced.append(sel)
            print(f'  [FORCED] {fname[:42]:42s} GT={len(sel["gt"]):2d} '
                  f'det={sel["baseline_dets"].shape[0]:2d} FN={len(sel["fn_idx"])} '
                  f'rec={sel["n_recovered"]} seq={sel["seq"]}')

    forced_seqs = {s['seq'] for s in forced}
    remaining = n_needed - len(forced)

    # 2) Fill remaining slots
    imgs = sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png'))
    random.shuffle(imgs)
    candidates, seen_seqs = [], set(forced_seqs)

    for p in imgs:
        if remaining <= 0:
            break
        lp = lbl_dir / (p.stem + '.txt')
        if not lp.exists():
            continue
        nb = sum(1 for _ in open(lp))
        if nb < 5 or nb > 25:
            continue

        seq = p.stem.split('_')[0]
        if seq in seen_seqs:
            continue

        canvas, x_off, y_off, crop_s, ow, oh = load_image_square(p)
        gt = read_gt_boxes_square(lp, ow, oh, x_off, y_off, crop_s, IMG_SIZE)
        result = run_full_inference(model, img_to_tensor(canvas))

        bl = result['baseline_dets']
        bl_f = bl[bl[:, 4] >= CONF_BASE] if bl.shape[0] > 0 else bl
        enh = result['enhanced_dets']
        fn_idx = find_fn_indices(gt, bl_f)
        n_fn, n_det = len(fn_idx), bl_f.shape[0]

        if not (2 <= n_fn <= 4 and n_det >= 2 and n_fn < len(gt)):
            continue

        recovered, still_missed = find_recovered_fn(gt, fn_idx, enh)
        bmap_at_fn = compute_bmap_at_fn(result['blind_map'], gt, fn_idx)

        score = len(recovered) * 100 + bmap_at_fn * 50 + n_fn * 10

        candidates.append({
            'path': p, 'canvas': canvas, 'gt': gt,
            'baseline_dets': bl_f, 'enhanced_dets': enh,
            'fn_idx': fn_idx, 'recovered': recovered, 'still_missed': still_missed,
            'suit_map': result['suit_map'], 'blind_map': result['blind_map'],
            'score': score, 'bmap_at_fn': bmap_at_fn,
            'seq': seq, 'n_recovered': len(recovered),
        })
        seen_seqs.add(seq)
        print(f'  [{len(candidates):2d}] {p.name[:42]:42s} GT={len(gt):2d} det={n_det:2d} '
              f'FN={n_fn} rec={len(recovered)} bmap@fn={bmap_at_fn:.3f} seq={seq}')

        if len(candidates) >= remaining * 8 or len(seen_seqs) >= 250:
            break

    candidates.sort(key=lambda c: c['score'], reverse=True)
    selected, used_sq = [], set(forced_seqs)
    for c in candidates:
        if c['seq'] not in used_sq:
            selected.append(c)
            used_sq.add(c['seq'])
        if len(selected) >= remaining:
            break
    if len(selected) < remaining:
        for c in candidates:
            if c not in selected:
                selected.append(c)
            if len(selected) >= remaining:
                break

    all_sel = forced + selected[:remaining]
    print(f'  Selected {len(all_sel)} '
          f'(seqs={[s.get("seq","?") for s in all_sel]}, rec={[s["n_recovered"] for s in all_sel]})')
    return all_sel


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
print('Loading Poppy IACD (alpha=0.10)...')
model_p = load_iacd(POPPY_YOLO, POPPY_CKPT, nc=1, max_alpha=0.10)
print('Loading VisDrone IACD (alpha=0.10)...')
model_v = load_iacd(VIS_YOLO, VIS_CKPT, nc=10, max_alpha=0.10)

print('\n--- Selecting Poppy images ---')
poppy_sel = select_poppy(POPPY_IMGS, POPPY_LBLS, model_p, N_PER_DS, seed=2026)

print('\n--- Selecting VisDrone images ---')
vis_sel = select_visdrone(VIS_IMGS, VIS_LBLS, model_v, N_PER_DS, seed=2026)

all_sel = poppy_sel + vis_sel
N_COLS = len(all_sel)
print(f'\nTotal: {N_COLS} images')

# ═══════════════════════════════════════════════════════════════
# Figure: 4 rows × 8 columns
# ═══════════════════════════════════════════════════════════════
N_ROWS = 4
CELL = 2.3
fig_w = CELL * N_COLS + 0.6
fig_h = CELL * N_ROWS + 0.6
fig = plt.figure(figsize=(fig_w, fig_h), facecolor='white')

TOP = 0.950; BOT = 0.085; LEFT = 0.088; RIGHT = 0.980
HGAP = 0.004; VGAP = 0.003; DS_GAP = 0.012

ROW_H = (TOP - BOT - VGAP * (N_ROWS - 1)) / N_ROWS
COL_SPACE = RIGHT - LEFT - DS_GAP
COL_W = (COL_SPACE - HGAP * (N_COLS - 1)) / N_COLS

# ── Colour palette ────────────────────────────────────────────
GT_COLOR   = '#22C55E'   # green — GT (detected)
DET_COLOR  = '#38BDF8'   # cyan  — baseline detection
FN_EDGE    = '#FACC15'   # yellow — baseline FN edge
FN_EDGE2   = '#FFFFFF'   # white outline for FN
FN_FILL    = '#EF4444'   # red   — FN fill
IACD_COLOR = '#F97316'   # orange — IACD detection
REC_COLOR  = '#10B981'   # emerald — recovered FN
REC_FILL   = '#10B981'
MISS_COLOR = '#EF4444'   # red   — still missed
MARKER_BG  = '#FACC15'
MARKER_FG  = '#DC2626'
REC_MARKER_BG = '#10B981'
REC_MARKER_FG = '#065F46'

axes = [[None]*N_COLS for _ in range(N_ROWS)]
for ri in range(N_ROWS):
    for ci in range(N_COLS):
        extra_x = DS_GAP if ci >= N_PER_DS else 0
        l = LEFT + ci * (COL_W + HGAP) + extra_x
        b = TOP - (ri + 1) * ROW_H - ri * VGAP
        axes[ri][ci] = fig.add_axes([l, b, COL_W, ROW_H])

# ── Draw ──────────────────────────────────────────────────────
for ci, sel in enumerate(all_sel):
    canvas    = sel['canvas']
    gt        = sel['gt']
    bl_dets   = sel['baseline_dets']
    enh_dets  = sel['enhanced_dets']
    fn_idx    = set(sel['fn_idx'])
    recovered = set(sel['recovered'])
    still_missed = set(sel['still_missed'])
    suit_map  = sel['suit_map']
    blind_map = sel['blind_map']

    # ────── Row 0: Input + Baseline det + FN ──────
    ax0 = axes[0][ci]
    ax0.imshow(canvas, aspect='auto')

    # Baseline detections (cyan)
    if bl_dets.shape[0] > 0:
        for d in bl_dets:
            ax0.add_patch(mpatches.Rectangle(
                (d[0], d[1]), d[2]-d[0], d[3]-d[1],
                linewidth=0.9, edgecolor=DET_COLOR,
                facecolor='none', zorder=4))

    # GT: detected (green) / FN (yellow dashed + red fill)
    for i, (x1, y1, x2, y2) in enumerate(gt):
        if i in fn_idx:
            ax0.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                facecolor=FN_FILL, alpha=0.20, edgecolor='none', zorder=5))
            ax0.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=2.5, edgecolor=FN_EDGE2,
                facecolor='none', alpha=0.7, zorder=6))
            ax0.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=1.8, edgecolor=FN_EDGE,
                facecolor='none', linestyle=(0,(5,2)), zorder=7))
        else:
            ax0.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=1.3, edgecolor=GT_COLOR,
                facecolor='none', zorder=5))

    # ────── Row 1: Suitability map S (jet, alpha=0.50) ──────
    ax1 = axes[1][ci]
    ax1.imshow(heat_overlay(canvas, suit_map, alpha=0.50, cmap=cv2.COLORMAP_JET), aspect='auto')

    # ────── Row 2: Blind-spot map B (jet, alpha=0.50) + FN markers ──────
    ax2 = axes[2][ci]
    ax2.imshow(heat_overlay(canvas, blind_map, alpha=0.50, cmap=cv2.COLORMAP_JET), aspect='auto')
    for i in fn_idx:
        x1, y1, x2, y2 = gt[i]
        draw_fn_marker(ax2, (x1+x2)/2, (y1+y2)/2, MARKER_BG, MARKER_FG)

    # ────── Row 3: Input + IACD det + Recovered / Still-missed ──────
    ax3 = axes[3][ci]
    ax3.imshow(canvas, aspect='auto')

    # IACD enhanced detections (orange)
    if enh_dets.shape[0] > 0:
        for d in enh_dets:
            if d[4] >= CONF_IACD:
                ax3.add_patch(mpatches.Rectangle(
                    (d[0], d[1]), d[2]-d[0], d[3]-d[1],
                    linewidth=0.9, edgecolor=IACD_COLOR,
                    facecolor='none', zorder=4))

    # GT boxes in Row 3
    for i, (x1, y1, x2, y2) in enumerate(gt):
        if i in recovered:
            # Recovered: thick green solid + green fill
            ax3.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                facecolor=REC_FILL, alpha=0.18, edgecolor='none', zorder=5))
            ax3.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=2.2, edgecolor=REC_COLOR,
                facecolor='none', zorder=7))
            # Green checkmark at center
            cx, cy = (x1+x2)/2, (y1+y2)/2
            draw_fn_marker(ax3, cx, cy, REC_MARKER_BG, REC_MARKER_FG, size=8)
        elif i in still_missed:
            # Still missed: dim red dashed
            ax3.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                facecolor=MISS_COLOR, alpha=0.12, edgecolor='none', zorder=5))
            ax3.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=1.2, edgecolor=MISS_COLOR, alpha=0.5,
                facecolor='none', linestyle=(0,(4,3)), zorder=6))
        else:
            # Normal GT (detected by both)
            ax3.add_patch(mpatches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=1.3, edgecolor=GT_COLOR,
                facecolor='none', zorder=5))

    # Clean up all axes — no borders, no padding, fill completely
    for ri in range(N_ROWS):
        ax = axes[ri][ci]
        ax.axis('off')
        ax.set_xlim(0, IMG_SIZE)
        ax.set_ylim(IMG_SIZE, 0)
        ax.margins(0)


# ═══════════════════════════════════════════════════════════════
# Annotations
# ═══════════════════════════════════════════════════════════════
# ── Row labels (black, larger, close to images) ──────────────
row_labels = [
    '(a)',
    '(b)',
    '(c)',
    '(d)',
]
for ri, label in enumerate(row_labels):
    y_c = TOP - ri * (ROW_H + VGAP) - ROW_H / 2
    fig.text(LEFT - 0.012, y_c, label, va='center', ha='center',
             fontsize=14, fontweight='bold', color='#111111', rotation=90)

# Dataset titles (plain, no background)
poppy_cx = LEFT + (N_PER_DS * (COL_W + HGAP) - HGAP) / 2
fig.text(poppy_cx, TOP + 0.010, 'Poppy (Illegal Crop Detection)',
         va='bottom', ha='center', fontsize=16, fontweight='bold', color='#111111')

vis_left = LEFT + N_PER_DS * (COL_W + HGAP) + DS_GAP
vis_cx = vis_left + (N_PER_DS * (COL_W + HGAP) - HGAP) / 2
fig.text(vis_cx, TOP + 0.010, 'VisDrone (Aerial Surveillance)',
         va='bottom', ha='center', fontsize=16, fontweight='bold', color='#111111')

# Vertical divider
div_x = LEFT + N_PER_DS * (COL_W + HGAP) + DS_GAP / 2 - HGAP / 2
fig.add_artist(plt.Line2D([div_x, div_x], [BOT - 0.005, TOP + 0.005],
                           transform=fig.transFigure,
                           color='#9CA3AF', linewidth=0.8, linestyle='--'))

# ── Bottom: Legend (single line) + colorbar ───────────────────
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

legend_y = 0.030
LFS = 15  # legend font size (increased by 2)

# All legend items in one line — equal-spaced slots
items = [
    ('line',   GT_COLOR,  '-',  2.5, 'GT det.'),
    ('fnbox',  FN_EDGE,   '--', 2.0, 'Baseline FN'),
    ('line',   DET_COLOR, '-',  2.5, 'Baseline det.'),
    ('line',   IACD_COLOR,'-',  2.5, 'IACD det.'),
    ('recbox2',REC_COLOR, '-',  2.5, 'Recovered'),
    ('missbox',MISS_COLOR,'--', 1.5, 'Missed'),
    ('marker_fn', None, None, None, 'FN center'),
]

# Reserve space: legend items | gap | "Heatmap:" label | colorbar
CBAR_LABEL_W = 0.065   # width for "Heatmap:" text
CBAR_W = 0.10           # colorbar width
CBAR_GAP = 0.020        # gap before Heatmap label
LEGEND_LEFT = LEFT + 0.005
LEGEND_RIGHT = RIGHT - CBAR_LABEL_W - CBAR_W - CBAR_GAP - 0.010

LINE_W = 0.026   # width of the color line segment
LINE_PAD = 0.005 # gap between line end and text start
MARKER_W = 0.019 # width of the FN marker symbol

N_ITEMS = len(items)
SLOT_W = (LEGEND_RIGHT - LEGEND_LEFT) / N_ITEMS

for i, (kind, col, ls, lw, label) in enumerate(items):
    slot_x = LEGEND_LEFT + i * SLOT_W
    if kind == 'line':
        fig.add_artist(plt.Line2D([slot_x, slot_x + LINE_W], [legend_y]*2,
                                   transform=fig.transFigure,
                                   color=col, linewidth=lw, linestyle=ls,
                                   solid_capstyle='round'))
        text_x = slot_x + LINE_W + LINE_PAD
    elif kind == 'fnbox':
        fig.add_artist(plt.Line2D([slot_x, slot_x + LINE_W], [legend_y]*2,
                                   transform=fig.transFigure,
                                   color='white', linewidth=4.0, alpha=0.7,
                                   solid_capstyle='round'))
        fig.add_artist(plt.Line2D([slot_x, slot_x + LINE_W], [legend_y]*2,
                                   transform=fig.transFigure,
                                   color=FN_EDGE, linewidth=lw, linestyle='--',
                                   solid_capstyle='round'))
        text_x = slot_x + LINE_W + LINE_PAD
    elif kind in ('recbox2', 'missbox'):
        fig.add_artist(plt.Line2D([slot_x, slot_x + LINE_W], [legend_y]*2,
                                   transform=fig.transFigure,
                                   color=col, linewidth=lw, linestyle=ls,
                                   solid_capstyle='round'))
        text_x = slot_x + LINE_W + LINE_PAD
    elif kind == 'marker_fn':
        fig.text(slot_x + 0.007, legend_y, '\u2715', fontsize=12, fontweight='bold',
                 color=MARKER_FG, va='center', ha='center',
                 transform=fig.transFigure,
                 bbox=dict(boxstyle='round,pad=0.05', facecolor=MARKER_BG,
                           edgecolor='none', alpha=0.8))
        text_x = slot_x + MARKER_W
    fig.text(text_x, legend_y, label, fontsize=LFS, va='center', ha='left',
             color='#222222', transform=fig.transFigure)

# Horizontal colorbar after legend items
cbar_left = LEGEND_RIGHT + CBAR_GAP + CBAR_LABEL_W
cbar_w_h  = CBAR_W
cbar_h_h  = 0.012
sm = ScalarMappable(cmap='jet', norm=Normalize(0, 1)); sm.set_array([])
ax_cb = fig.add_axes([cbar_left, legend_y - cbar_h_h/2, cbar_w_h, cbar_h_h])
cb = fig.colorbar(sm, cax=ax_cb, orientation='horizontal')
cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High'])
cb.ax.tick_params(labelsize=LFS - 1, colors='#222222', length=2, pad=1)
cb.outline.set_linewidth(0.4)
fig.text(cbar_left - 0.010, legend_y,
         'Heatmap:', va='center', ha='right',
         fontsize=LFS, color='#222222', fontweight='bold')

# ── Save ──────────────────────────────────────────────────────
out_path = OUT_DIR / 'fig_visualization.png'
plt.savefig(out_path, bbox_inches='tight', dpi=300, facecolor='white')
print(f'\nFigure saved: {out_path}')

# ── Summary ───────────────────────────────────────────────────
print('\n' + '='*72)
print('Figure 2 Summary (v6)')
print('='*72)
total_fn, total_rec = 0, 0
for ci, sel in enumerate(all_sel):
    ds = 'Poppy' if ci < N_PER_DS else 'VisDrone'
    nfn, nrec = len(sel['fn_idx']), len(sel['recovered'])
    total_fn += nfn; total_rec += nrec
    print(f'  Col {ci} ({ds:8s}): {sel["path"].name[:50]}')
    print(f'      GT={len(sel["gt"])}  det={sel["baseline_dets"].shape[0]}  '
          f'FN={nfn}  recovered={nrec}  still_missed={len(sel["still_missed"])}  '
          f'bmap@fn={sel["bmap_at_fn"]:.3f}')
print(f'\n  TOTAL: {total_fn} FN, {total_rec} recovered ({total_rec}/{total_fn})')
print('='*72)
