import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # force CPU, do not touch the busy GPU
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_iacd as T

torch.set_grad_enabled(False)
WEIGHTS = {
    "yolov11s": T.YOLO_WEIGHTS["yolov11s"]["poppy"],
    "yolov11m": T.YOLO_WEIGHTS["yolov11m"]["poppy"],
    "yolov11l": T.YOLO_WEIGHTS["yolov11l"]["poppy"],
}

def group_counts(model):
    g = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        top = name.split(".")[0]
        g[top] = g.get(top, 0) + p.numel()
    return g

print("scale,frozen_yolo,trainable_iacd,total,c3,c4,c5")
rows = {}
for scale, w in WEIGHTS.items():
    m = T.IACD(yolo_weights=w, n_rounds=2, num_classes=1, max_alpha=0.10).to("cpu")
    n_iacd = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in m.yolo_model.parameters())
    c3 = m.attn_p3.gate[0].in_channels - 1 if hasattr(m.attn_p3, "gate") else None
    rows[scale] = (n_frozen, n_iacd, group_counts(m))
    print(f"{scale},{n_frozen},{n_iacd},{n_frozen+n_iacd}")
    del m

print("\n===== EXACT (integers) =====")
for scale,(nf,ni,g) in rows.items():
    print(f"\n{scale}: frozen_yolo={nf:,}  trainable_iacd={ni:,}  total={nf+ni:,}")
    print(f"   -> frozen={nf/1e6:.3f}M  trainable={ni/1e6:.3f}M  total={(nf+ni)/1e6:.3f}M")
    for k,v in sorted(g.items(), key=lambda x:-x[1]):
        print(f"      {k:14s} {v:>10,}")
