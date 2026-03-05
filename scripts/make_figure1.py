"""
Figure 1: IACD Architecture — clean two-level flow diagram.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

OUT_DIR = Path('/root/autodl-fs/poppy/paper-template-Latest')

# ── Palette ────────────────────────────────────────────────────
CF  = '#2B6CB0'   # frozen YOLO  — blue
CT  = '#276749'   # trainable    — green
CH  = '#C05621'   # HiderBranch  — orange
CA  = '#553C9A'   # Attention    — purple
CL  = '#C53030'   # loop / arrow — red
CB  = '#F7FAFC'   # background
CS  = '#EDF2F7'   # section bg
CG  = '#4A5568'   # gray text / arrows

FW, FH = 15.0, 5.6
fig = plt.figure(figsize=(FW, FH), dpi=200)
ax  = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW); ax.set_ylim(0, FH)
ax.axis('off'); fig.patch.set_facecolor(CB)

# ── Primitives ─────────────────────────────────────────────────
def rect(cx, cy, w, h, fc, ec='white', lw=1.8, alpha=1.0, zorder=3, r=0.25):
    p = FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                       boxstyle=f'round,pad={r}',
                       facecolor=fc, edgecolor=ec,
                       linewidth=lw, alpha=alpha, zorder=zorder,
                       clip_on=False)
    ax.add_patch(p)

def label(cx, cy, s, fs=9, c='white', bold=True, ha='center', va='center',
          z=6, style='normal'):
    ax.text(cx, cy, s, ha=ha, va=va, fontsize=fs, color=c,
            fontweight='bold' if bold else 'normal',
            fontstyle=style, zorder=z)

def arr(x1, y1, x2, y2, c=CG, lw=1.7, hw=0.22, conn='arc3,rad=0', z=4):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle=f'->,head_length={hw},head_width={hw*0.55}',
                    color=c, lw=lw, connectionstyle=conn),
                zorder=z)

def note(cx, cy, s, fs=7.5, c=CG, bold=False, ha='center'):
    label(cx, cy, s, fs=fs, c=c, bold=bold, ha=ha, z=6)

# ═══════════════════════════════════════════════════════════════
# TOP ROW  (y = 3.9):  main Seeker path
# ═══════════════════════════════════════════════════════════════
Y_TOP = 3.85
Y_BOT = 1.55

# ── 1. Input ──────────────────────────────────────────────────
rect(0.95, Y_TOP, 1.40, 0.92, CS, ec='#CBD5E0', lw=1.2)
# mini 'image' icon
from matplotlib.patches import Rectangle as Rec
ax.add_patch(Rec((0.32, Y_TOP-0.28), 1.20, 0.58,
                  facecolor='#68D391', edgecolor='white', lw=0.8, zorder=5))
# poppy dots
for _ in range(14):
    np.random.seed(_ * 7)
    cx = 0.38 + np.random.rand() * 1.07
    cy = Y_TOP - 0.22 + np.random.rand() * 0.44
    ax.add_patch(plt.Circle((cx, cy), 0.05+np.random.rand()*0.04,
                             color='#FC8181', zorder=6))
label(0.95, Y_TOP - 0.50, 'Input\n640×640', fs=8, c='#2D3748')

# ── 2. Frozen YOLOv11m ────────────────────────────────────────
rect(3.10, Y_TOP, 2.60, 1.10, CF, lw=2.2)
label(3.10, Y_TOP + 0.22, 'Frozen YOLOv11m', fs=10.5)
label(3.10, Y_TOP - 0.12, '(Seeker  ·  20.1M params)', fs=7.8, bold=False,
      style='italic')
label(3.10, Y_TOP - 0.38, '❄  frozen  —  no gradient', fs=7.5,
      c='#BEE3F8', bold=False)

# ── 3. Hook outputs P3/P4/P5 ─────────────────────────────────
px_list = [5.20, 5.20, 5.20]   # x positions (will fan out)
py_list = [Y_TOP + 0.30, Y_TOP, Y_TOP - 0.30]
labels_p = ['P3  80²×256', 'P4  40²×512', 'P5  20²×512']
for px, py, lb in zip(px_list, py_list, labels_p):
    rect(px + 0.80, py, 1.60, 0.32, CF, ec='#90CDF4', lw=1.3)
    label(px + 0.80, py, lb, fs=8.0)

# hook dots on YOLO right edge
for py in py_list:
    ax.plot(4.41, py, 'o', color='#90CDF4', ms=6, zorder=8)
    arr(4.42, py, 5.50, py, c='#90CDF4', lw=1.4, hw=0.18)

# ── 4. Feature Projections ────────────────────────────────────
for py in py_list:
    arr(6.62, py, 7.15, py, c=CT, lw=1.4, hw=0.18)
for py in py_list:
    rect(7.75, py, 1.10, 0.32, CT, lw=1.3)
    label(7.75, py, '1×1 Conv  →  256ch', fs=7.8)
note(7.25, Y_TOP + 0.75, 'Feature Projections (trainable)', fs=8,
     c=CT, bold=True)
note(7.25, Y_TOP + 0.50, 'p₃, p₄, p₅', fs=7.5, c=CT, bold=False)

# ── 5. Attention Gates ────────────────────────────────────────
rect(10.60, Y_TOP, 2.20, 1.10, CA, lw=2.2)
label(10.60, Y_TOP + 0.30, 'Attention Gates ×3', fs=10.0)
label(10.60, Y_TOP - 0.00, 'P̃ₖ = Pₖ·(1 + α·Aₖ·B)', fs=8.2, bold=False,
      style='italic')
label(10.60, Y_TOP - 0.28, 'trainable  ·  ~3M params', fs=7.5,
      c='#E9D8FD', bold=False)

for py in py_list:
    arr(8.32, py, 9.48, py, c=CA, lw=1.4, hw=0.18)

# ── 6. Detection Head ────────────────────────────────────────
rect(13.05, Y_TOP, 1.80, 1.00, CF, lw=2.2)
label(13.05, Y_TOP + 0.22, 'Frozen', fs=9)
label(13.05, Y_TOP - 0.08, 'Detection', fs=9.5)
label(13.05, Y_TOP - 0.34, 'Head', fs=9.5)

arr(11.72, Y_TOP, 12.13, Y_TOP, c=CA, lw=1.8, hw=0.22)

# ── 7. Detections R_t ─────────────────────────────────────────
rect(14.52, Y_TOP, 0.88, 0.72, '#2C5282', lw=1.5)
label(14.52, Y_TOP + 0.10, 'R_t', fs=12)
label(14.52, Y_TOP - 0.16, 'dets', fs=7.5, bold=False)
arr(13.96, Y_TOP, 14.06, Y_TOP, c=CG, lw=1.8, hw=0.22)

# ── Input arrow ───────────────────────────────────────────────
arr(1.67, Y_TOP, 1.78, Y_TOP, c=CG, lw=1.8, hw=0.22)

# ═══════════════════════════════════════════════════════════════
# BOTTOM ROW  (y = Y_BOT):  Hider Branch
# ═══════════════════════════════════════════════════════════════

# ── Environment Analyzer ──────────────────────────────────────
rect(7.25, Y_BOT, 2.20, 0.92, CH, lw=2.0)
label(7.25, Y_BOT + 0.22, 'Environment Analyzer', fs=9.5)
label(7.25, Y_BOT - 0.10, 'texture · edge · semantic', fs=7.8,
      bold=False, style='italic')

# p3/p4/p5 fans down to EA
for py in py_list:
    ax.annotate('', xy=(6.15, Y_BOT), xytext=(7.75, py),
                arrowprops=dict(
                    arrowstyle=f'->,head_length=0.18,head_width=0.11',
                    color=CH, lw=1.2,
                    connectionstyle=f'arc3,rad={0.2 - py_list.index(py)*0.18}'),
                zorder=4)
arr(6.15, Y_BOT, 6.14, Y_BOT, c=CH, lw=0.1)  # dummy for start dot

# suit_map arrow + label
arr(8.37, Y_BOT, 9.15, Y_BOT, c='#DD6B20', lw=1.5, hw=0.20)
note(8.76, Y_BOT + 0.24, 'suit_map S', fs=7.5, c='#DD6B20', bold=True)

# ── Blind Spot Predictor ──────────────────────────────────────
rect(10.05, Y_BOT, 1.70, 0.92, CH, lw=2.0)
label(10.05, Y_BOT + 0.22, 'Blind Spot', fs=9.5)
label(10.05, Y_BOT - 0.10, 'Predictor', fs=9.5)
label(10.05, Y_BOT - 0.33, '(trainable)', fs=7.5, bold=False, style='italic',
      c='#FEEBC8')

# blind_map B arrow up to Attention Gates
arr(10.92, Y_BOT, 10.92, Y_BOT + 0.82, c='#DD6B20', lw=2.0, hw=0.25)
note(11.32, Y_BOT + 0.45, 'blind_map B', fs=8.0, c='#DD6B20', bold=True)

# ── Confidence Map Generator ──────────────────────────────────
rect(13.05, Y_BOT, 1.80, 0.78, '#2D3748', lw=1.5)
label(13.05, Y_BOT + 0.14, 'Conf. Map', fs=8.5)
label(13.05, Y_BOT - 0.12, 'Generator', fs=8.5)

# det_map feedback:  ConfMapGen  →  BlindPredictor  (left arrow)
arr(12.13, Y_BOT, 10.92, Y_BOT, c=CL, lw=1.7, hw=0.22)
note(11.52, Y_BOT - 0.32, 'det_map', fs=7.5, c=CL, bold=True)

# Detections → ConfMapGen  (down arrow)
ax.annotate('', xy=(13.05, Y_BOT + 0.40), xytext=(14.52, Y_TOP - 0.38),
            arrowprops=dict(
                arrowstyle=f'->,head_length=0.22,head_width=0.14',
                color=CL, lw=1.7,
                connectionstyle='arc3,rad=0.35'), zorder=4)

# ── Hider Branch bounding box ─────────────────────────────────
hider_box = FancyBboxPatch((5.70, Y_BOT - 0.72), 6.90, 1.70,
                            boxstyle='round,pad=0.12',
                            facecolor='none',
                            edgecolor='#DD6B20', linewidth=1.6,
                            linestyle='--', zorder=2)
ax.add_patch(hider_box)
label(7.25, Y_BOT + 0.78, 'Hider Branch  (trainable · ~7M params)',
      fs=9.5, c='#DD6B20', bold=True)

# ═══════════════════════════════════════════════════════════════
# Iterative loop annotation
# ═══════════════════════════════════════════════════════════════
ax.annotate('', xy=(0.50, 4.60), xytext=(14.80, 4.60),
            arrowprops=dict(arrowstyle='<->', color='#A0AEC0', lw=1.2))
note(7.65, 4.75, 'T = 2  iterative rounds  (R₀ → det_map → B → R₁)',
     fs=8.5, c='#718096')

# ═══════════════════════════════════════════════════════════════
# Legend
# ═══════════════════════════════════════════════════════════════
legend = [
    (CF, '❄ Frozen (no grad)'),
    (CT, 'Trainable — projections'),
    (CH, 'Trainable — HiderBranch'),
    (CA, 'Trainable — AttentionGates'),
]
for i, (c, txt_) in enumerate(legend):
    lx = 0.50 + i * 3.60
    rect(lx + 0.18, 0.42, 0.32, 0.26, c, lw=0.8)
    note(lx + 0.68, 0.42, txt_, fs=8.0, c='#2D3748', ha='left')

plt.savefig(OUT_DIR / 'fig_architecture.png',
            bbox_inches='tight', facecolor=CB, dpi=300)
print('Figure 1 saved.')
