#!/usr/bin/env python3
"""Build the compact JSON files that the interactive page reads.

Inputs  (all inside this repository, nothing else is used):
  outputs/ablation/<tag>/<dataset>/run<k>/{evaluation_summary.json,results.csv,args.yaml}
  outputs/dynamic_vs_static.json
  outputs/benchmark_inference.json
Outputs (written next to this script's parent folder, docs/data/):
  ablation.json   per-seed final metrics of every ablation run, plus the numbers printed in the paper
  replay.json     per-epoch training log (gate strength and losses) of every run
  perimage.json   per-image false-negative counts, static vs dynamic blind map

Run from the repository root:   python3 docs/data/tools/build_data.py
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "data"
ABL = ROOT / "outputs" / "ablation"

# repository folder -> (page id, label, what the paper calls it)
VARIANTS = [
    ("alpha10", "full", "IACD full", "T = 2, αmax = 0.10"),
    ("wo_env_analyzer", "wo_env", "w/o Environment Analyzer", "T = 2"),
    ("wo_blind_predictor", "wo_bp", "w/o Blind Spot Predictor", "T = 2"),
    ("t1", "t1", "w/o iterative (T = 1)", "T = 1"),
]

# Table 3 of the camera-ready paper, as printed (mean, std).  Column order: mAP@0.5, mAP@.5:.95, R, F1
PAPER_T3 = {
    "poppy": {
        "baseline": [[88.40, 0.20], [82.41, 0.21], [79.79, 0.32], [86.23, 0.21]],
        "wo_env":   [[88.83, 0.01], [82.73, 0.02], [80.11, 0.02], [86.12, 0.02]],
        "wo_bp":    [[88.81, 0.02], [82.68, 0.03], [80.12, 0.02], [86.13, 0.01]],
        "t1":       [[88.84, 0.01], [82.74, 0.01], [80.11, 0.02], [86.12, 0.02]],
        "alpha05":  [[88.83, 0.00], [82.72, 0.01], [80.10, 0.00], [86.11, 0.02]],
        "full":     [[88.87, 0.02], [82.83, 0.02], [80.07, 0.00], [86.23, 0.00]],
    },
    "visdrone": {
        "baseline": [[38.59, 0.27], [22.93, 0.14], [39.95, 0.65], [44.73, 0.30]],
        "wo_env":   [[38.64, 0.01], [22.94, 0.01], [39.82, 0.03], [44.93, 0.02]],
        "wo_bp":    [[38.64, 0.00], [22.93, 0.00], [39.79, 0.03], [44.93, 0.04]],
        "t1":       [[38.64, 0.00], [22.93, 0.00], [39.84, 0.02], [44.89, 0.01]],
        "alpha05":  [[38.64, 0.00], [22.93, 0.01], [39.80, 0.02], [44.90, 0.04]],
        "full":     [[38.65, 0.00], [22.93, 0.01], [39.78, 0.01], [45.00, 0.01]],
    },
}


def read_yaml_flat(path):
    d = {}
    for line in path.read_text().splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def build_ablation():
    out = {"datasets": {}}
    for ds in ("poppy", "visdrone"):
        entry = {"paper": PAPER_T3[ds], "variants": {}}
        host = None
        host_zero = []
        for folder, vid, label, note in VARIANTS:
            runs = []
            for k in (1, 2, 3):
                p = ABL / folder / ds / f"run{k}"
                ev = json.loads((p / "evaluation_summary.json").read_text())
                args = read_yaml_flat(p / "args.yaml")
                m = ev["all_evaluations"]["uniform_0.3_blind_map"]
                z = ev["all_evaluations"]["zero_blind_map"]
                host = ev["baseline_comparison"]["baseline_map50"]
                host_zero.append(z["mAP50"])
                runs.append({
                    "seed": ev["seed"], "epochs": ev["epochs_trained"],
                    "map50": m["mAP50"] * 100, "map5095": m["mAP50_95"] * 100,
                    "precision": m["precision"] * 100, "recall": m["recall"] * 100,
                    "alpha_max": float(args["max_alpha"]), "rounds": int(args["n_rounds"]),
                    "env": args["use_env_analyzer"] == "true", "bp": args["use_blind_predictor"] == "true",
                    "yolo_weights": args["yolo_weights"].split("/")[-3:],
                })
            entry["variants"][vid] = {"label": label, "note": note, "folder": folder, "runs": runs}
        entry["host_map50"] = host * 100            # frozen YOLOv11m checkpoint (baseline run 1), as logged by the training script
        entry["host_zero_map50"] = sum(host_zero) / len(host_zero) * 100  # same model, blind map B = 0
        out["datasets"][ds] = entry
    (OUT / "ablation.json").write_text(json.dumps(out, separators=(",", ":")))
    return out


def build_replay():
    out = {}
    for folder, vid, label, note in VARIANTS:
        for ds in ("poppy", "visdrone"):
            for k in (1, 2, 3):
                p = ABL / folder / ds / f"run{k}"
                rows = list(csv.DictReader(open(p / "results.csv")))
                args = read_yaml_flat(p / "args.yaml")
                out[f"{vid}/{ds}/{k}"] = {
                    "alpha_max": float(args["max_alpha"]),
                    "alpha_p3": [round(float(r["alpha_p3"]), 5) for r in rows],
                    "hider": [round(float(r["hider_loss"]), 5) for r in rows],
                    "det": [round(float(r["det_loss"]), 4) for r in rows],
                    "gate": [round(float(r["gate_loss"]), 4) for r in rows],
                }
    (OUT / "replay.json").write_text(json.dumps(out, separators=(",", ":")))


def build_perimage():
    d = json.loads((ROOT / "outputs" / "dynamic_vs_static.json").read_text())
    out = {}
    for ds, rows in d.items():
        out[ds] = {
            "name": [r["image"] for r in rows],
            "gt": [r["n_gt"] for r in rows],
            "base": [r["baseline_fn"] for r in rows],
            "static": [r["static_fn"] for r in rows],
            "dynamic": [r["dynamic_fn"] for r in rows],
            "bmean": [round(r["bmap_mean"], 3) for r in rows],
            "bmax": [round(r["bmap_max"], 3) for r in rows],
        }
    (OUT / "perimage.json").write_text(json.dumps(out, separators=(",", ":")))
    return out


if __name__ == "__main__":
    a = build_ablation()
    build_replay()
    p = build_perimage()
    for ds, e in a["datasets"].items():
        print(ds, "host", round(e["host_map50"], 3), "host with B=0", round(e["host_zero_map50"], 3))
        for vid, v in e["variants"].items():
            xs = [r["map50"] for r in v["runs"]]
            mu = sum(xs) / 3
            sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / 3)
            print("  ", vid, round(mu, 3), "+-", round(sd, 3), "alpha_max", v["runs"][0]["alpha_max"])
    for ds, e in p.items():
        print(ds, len(e["name"]), "images", sum(e["gt"]), "boxes")
