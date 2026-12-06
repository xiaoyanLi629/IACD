# Data behind the interactive page

Everything the page at `docs/index.html` shows comes from one of two places: the camera-ready paper (ECCV 2026, Springer LNCS, pp. 619-635, DOI 10.1007/978-3-032-37372-4_34) or the result files in this repository's `outputs/` folder. Nothing is estimated, interpolated or invented, with one exception that the page labels as such: the toy field in the Seeker and Hider section and the five schematic planes of the layer stack are drawings, not data.

The image datasets (Poppy and VisDrone-DET) are not part of the repository and are not on the page. The only pictures are crops of the paper's own Figs. 1, 2 and 3.

## Files

| File | What it holds | Source | How it was made |
| --- | --- | --- | --- |
| `ablation.json` | final mAP@0.5 and related metrics of every ablation run (four variants, three seeds, two datasets), the numbers printed in Table 3, and the frozen host checkpoint's mAP | `outputs/ablation/<variant>/<dataset>/run<k>/evaluation_summary.json` and `args.yaml`; Table 3 of the paper | `tools/build_data.py` |
| `replay.json` | per-epoch gate strength alpha of the P3 gate, and the Hider, detection and gate losses, of the same 24 runs | `outputs/ablation/.../results.csv` | `tools/build_data.py` |
| `perimage.json` | per-image counts of ground-truth boxes missed at confidence 0.25 or more: first pass, fixed blind map, per-image blind map; mean and maximum of the per-image map | `outputs/dynamic_vs_static.json` | `tools/build_data.py` |
| `scenes/*.jpg` | the 32 panels (eight scenes, rows a to d) of the paper's Fig. 3 | camera-ready PDF | `tools/crop_fig3.py` |
| `../assets/fig1.jpg`, `fig2.jpg` | Figs. 1 and 2 of the paper | camera-ready PDF | `pdfimages` |

To rebuild the three JSON files, run `python3 docs/data/tools/build_data.py` from the repository root. To cut the scene crops again, extract the 2000 by 1113 raster of Fig. 3 with `pdfimages -png 2026_ECCV_IACD.pdf img` and follow the usage note at the top of `tools/crop_fig3.py`. The crops are enlarged 2x with Lanczos resampling so that the browser magnifies less; no pixel content is added or retouched.

## Where each number on the page comes from

The comparison with nine baseline detectors (Tables 1 and 2), the capacity comparison (Table 4) and the latency table (Table 6) are typed from the paper into `js/parts.js` and `index.html`. The latency values were checked against `outputs/benchmark_inference.json` (13.43 ms and 74.5 FPS for the plain detector, 227 MB peak GPU memory; 263 MB with IACD).

The ablation chart uses the repository's run files for the three seeds of each variant and the paper's Table 3 for the row that has no run files (alpha-max 0.05 with T = 2). Standard deviations computed on the page are population standard deviations (divide by three); the paper does not say which convention it uses.

The per-image chart reproduces Table 5 for VisDrone: 37,093 boxes missed by the first pass, 36,989 with the fixed map and 36,233 with the per-image map, over 1,610 images; 513 images better, 73 worse and 1,024 unchanged.

The training replay reads the logged alpha of the P3 gate. In all 24 logged runs it reaches 99 percent of its cap at epoch 65 to 67 (Poppy) or epoch 26 to 27 (VisDrone). Only the P3 gate is logged.

## Where the paper and the repository do not agree

These are stated on the page where they matter, and listed here so that they can be checked.

- The Poppy per-image file holds 871 images (2,970 boxes, every image with at least one box). The paper reports 1,033 test images and does not say why the file has fewer. `configs/unified_poppy.yaml` also names 750 validation and 750 test images, against 1,034 and 1,033 in the paper.
- The row "alpha-max 0.05, T = 2" of Table 3 has no run files in `outputs/ablation/`.
- In the run files the three component ablations and the T = 1 variant use alpha-max 0.05, and the full model uses 0.10. The paper's text describes them as one family.
- All IACD runs wrap the same frozen YOLOv11m checkpoint, which is the best of the five baseline runs (88.749 mAP@0.5 on Poppy, 38.636 on VisDrone). Measured against that checkpoint the gains are +0.125 and +0.012 points, not the +0.47 and +0.06 points against the five-run baseline mean that the paper's tables show.
- The headline mAP is measured with one uniform blind map (B = 0.3 in every cell, "hook mode") and the Hider is not run. The per-image mode is judged by counts of missed boxes (Table 5), not by mAP.
- On Poppy the per-image counts are 499 (first pass), 504 (fixed map) and 502 (per-image map); neither mode lowers the count below the first pass.
- The README of the repository says "anonymous submission" and "research purposes only"; the camera-ready paper is published and the repository has no LICENSE file. The page's footer states the licence of the page code only.
- The paper does not say how the eight examples of Fig. 3 were chosen, or whether they were produced in hook mode or with the full pipeline.

## Figure credits

Figs. 1, 2 and 3 are the authors' own figures from the paper and are used here unmodified except for cropping and enlargement.
