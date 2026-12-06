#!/usr/bin/env python3
"""Cut the 32 panels out of Fig. 3 of the camera-ready paper (eight scenes x four rows a-d).

Usage:
  pdfimages -png 2026_ECCV_IACD.pdf img          # the 2000 x 1113 raster of Fig. 3 is img-003.png
  python3 crop_fig3.py img-003.png ../scenes ../../assets
Each panel is 231 x 240 px in the paper's raster; it is enlarged 2x with Lanczos only so that the
browser has to magnify less. No pixel content is added or retouched.
"""
import sys
from pathlib import Path
from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
im = Image.open(src).convert("RGB")
cx = [48, 287, 526, 765, 1030, 1270, 1509, 1748]   # left edge of each of the eight columns
ry = [49, 291, 533, 775]                            # top edge of rows (a) (b) (c) (d)
w, h = 231, 240
names = ["poppy1", "poppy2", "poppy3", "poppy4", "visdrone1", "visdrone2", "visdrone3", "visdrone4"]
for i, n in enumerate(names):
    for j, r in enumerate("abcd"):
        t = im.crop((cx[i], ry[j], cx[i] + w, ry[j] + h)).resize((w * 2, h * 2), Image.LANCZOS)
        t.save(out / f"{n}_{r}.jpg", quality=88, optimize=True)
