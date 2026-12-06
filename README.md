# IACD: Blind Spot Discovery via Iterative Seeker-Hider Collaboration for Concealed Object Detection

> Published at ECCV 2026 (Springer LNCS, pp. 619–635, DOI: [10.1007/978-3-032-37372-4_34](https://doi.org/10.1007/978-3-032-37372-4_34))

Interactive page: [lixiaoyan629.com/IACD](https://lixiaoyan629.com/IACD/)

---

## Overview

IACD is a dual-perspective detection framework that pairs a **frozen pretrained detector (Seeker)** with a lightweight trainable module **(Hider)** that reasons inversely: *given the environment, where would a target be hidden?*

The Hider analyzes environmental concealment suitability, identifies the Seeker's blind spots, and residually amplifies neck features via attention gates before a second detection pass — requiring no manual concealment annotations.

## Main Results

### Poppy Illegal Crop Detection

| Model | mAP@0.5 | mAP@.5:.95 | P | R | F1 |
|-------|---------|-----------|---|---|-----|
| YOLOv11m (baseline) | 88.40±0.20 | 82.41±0.21 | 93.80±0.66 | 79.79±0.32 | 86.23±0.21 |
| **IACD (ours)** | **88.87±0.02** | **82.83±0.02** | 93.41±0.01 | **80.07±0.00** | **86.23±0.00** |

### VisDrone Aerial Surveillance

| Model | mAP@0.5 | mAP@.5:.95 | P | R | F1 |
|-------|---------|-----------|---|---|-----|
| YOLOv11m (baseline) | 38.59±0.27 | 22.93±0.14 | 50.81±0.55 | 39.95±0.65 | 44.73±0.30 |
| **IACD (ours)** | **38.65±0.00** | **22.93±0.01** | **51.81±0.01** | 39.78±0.01 | **45.00±0.01** |

All results are mean±std over 3 seeds.

---

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=2.0`, `ultralytics>=8.0`, `torchvision`, `numpy`, `opencv-python`

---

## Data Preparation

### Poppy Dataset
The Poppy illegal crop detection dataset is available at [Roboflow Universe](https://universe.roboflow.com).
After downloading, run:
```bash
python experiment/data/prepare_unified_dataset.py
```

### VisDrone Dataset
```bash
python scripts/download_visdrone.py
python scripts/convert_visdrone_to_yolo.py
```

---

## Training

### Train IACD
```bash
# Poppy dataset
python scripts/train_iacd.py --dataset poppy --epochs 300 --batch-size 16 \
    --lr 1e-3 --max-alpha 0.10 --n-rounds 2 --seed 42

# VisDrone dataset
python scripts/train_iacd.py --dataset visdrone --epochs 300 --batch-size 16 \
    --lr 1e-3 --max-alpha 0.10 --n-rounds 2 --seed 42
```

### Train Baselines
```bash
python scripts/train_baseline.py --model yolov11m --dataset poppy --seed 42
```

### Ablation Study
```bash
bash scripts/run_ablation.sh
```

---

## Evaluation

Evaluation is performed via the standard Ultralytics `model.val()` pipeline with AttentionGate hooks installed. This ensures a fair comparison with the baseline under identical evaluation conditions.

Results are automatically saved to `outputs/` as `evaluation_summary.json`.

---

## Project Structure

```
├── scripts/
│   ├── train_iacd.py              # IACD training (main script)
│   ├── train_baseline.py          # Baseline training
│   ├── run_ablation.sh            # Ablation experiments
│   ├── run_parallel_baselines.sh  # Parallel baseline training
│   ├── download_visdrone.py       # VisDrone dataset download
│   └── convert_visdrone_to_yolo.py
├── src/
│   ├── models/                    # Hider, AttentionGate, AuxDetHead
│   ├── data/                      # Data loading and augmentation
│   ├── losses/                    # Loss functions
│   └── evaluation/                # Evaluation metrics
├── configs/
│   ├── default.yaml               # Default training configuration
│   └── ablation.yaml              # Ablation study configurations
├── experiment/data/
│   ├── prepare_unified_dataset.py # Poppy data preparation
│   ├── unified_poppy.yaml         # Poppy dataset config
│   └── VisDrone/data.yaml         # VisDrone dataset config
├── outputs/                       # Evaluation results (JSON)
└── requirements.txt
```

---

## Datasets

| Dataset | Train | Val | Test | Classes |
|---------|-------|-----|------|---------|
| Poppy | 4,723 | 1,034 | 1,033 | 1 |
| VisDrone | 6,471 | 548 | 1,610 | 10 |

---

## License

This project is for research purposes only.
