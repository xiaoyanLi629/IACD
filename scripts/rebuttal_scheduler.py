#!/usr/bin/env python3
"""
YOLOv11l/x baseline training scheduler for parameter-neutral comparison.

Sweep: {yolov11l, yolov11x} x {poppy, visdrone} x seeds {42, 123, 2024} = 12 jobs.

Per-GPU capacity (RTX 5090 32GB, batch=16 imgsz=640):
  - 2x v11l (~13.2GB each, total ~26GB) OR
  - 1x v11x (~17.2GB)
  No mixing of v11l + v11x on the same GPU (1l+1x = 30.4GB, OOM-prone in val phase).

Run order: launch v11l first (small), then v11x (drains slower).
"""
import subprocess, time, os, sys
from pathlib import Path

PROJECT_OUT = Path("/root/autodl-fs/poppy/outputs/baselines")
LOG_DIR = Path("/autodl-fs/data/poppy/scripts/rebuttal_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEED_TO_RUN = {42: 1, 123: 2, 2024: 3}
SEEDS = [42, 123, 2024]
DATASETS = ["poppy", "visdrone"]
MODELS = ["yolov11l", "yolov11x"]
GPUS = [0, 1]
POLL = 60  # seconds

# Build job list. v11l first so big v11x has the GPUs to itself later.
JOBS = []
for model in MODELS:
    for ds in DATASETS:
        for seed in SEEDS:
            JOBS.append((model, ds, seed))


def run_dir(model, ds, seed):
    return PROJECT_OUT / ds / f"{model}_run{SEED_TO_RUN[seed]}"


def is_done(model, ds, seed):
    return (run_dir(model, ds, seed) / "evaluation_summary.json").exists()


def get_running():
    """Parse pgrep for live train_baseline jobs, deduped by (model,ds,seed).
    Each Ultralytics training also spawns ~24 dataloader workers with identical
    cmdlines; we collapse them to a single logical job."""
    res = subprocess.run(["pgrep", "-af", "train_baseline.py"],
                         capture_output=True, text=True)
    seen = {}
    for line in res.stdout.splitlines():
        if " --model yolov11" not in line:
            continue
        toks = line.split()
        try:
            pid = int(toks[0])
            d = {}
            d["model"] = toks[toks.index("--model") + 1]
            d["ds"] = toks[toks.index("--dataset") + 1]
            d["seed"] = int(toks[toks.index("--seed") + 1])
            d["gpu"] = int(toks[toks.index("--device") + 1])
            d["pid"] = pid
            key = (d["model"], d["ds"], d["seed"])
            seen.setdefault(key, d)  # keep first PID seen (parent or worker; doesn't matter)
        except (ValueError, IndexError):
            pass
    return list(seen.values())


def gpu_can_accept(gpu, running):
    """Return list of model names this GPU has capacity for."""
    on_gpu = [j for j in running if j["gpu"] == gpu]
    if not on_gpu:
        return ["yolov11l", "yolov11x"]
    types = {j["model"] for j in on_gpu}
    if "yolov11x" in types:
        return []
    if "yolov11l" in types and len(on_gpu) >= 2:
        return []
    if "yolov11l" in types and len(on_gpu) == 1:
        return ["yolov11l"]
    return []


def launch(model, ds, seed, gpu):
    run_n = SEED_TO_RUN[seed]
    name = f"{model}_run{run_n}"
    log = LOG_DIR / f"{model}_{ds}_seed{seed}.log"
    cmd = (
        f"nohup python3 /autodl-fs/data/poppy/scripts/train_baseline.py "
        f"--model {model} --dataset {ds} --seed {seed} --device {gpu} "
        f"--batch-size 16 --epochs 300 "
        f"--project {PROJECT_OUT}/{ds} --name {name} "
        f"> {log} 2>&1 &"
    )
    subprocess.Popen(["/bin/bash", "-c", cmd])
    print(f"[LAUNCH] {model:9s} {ds:8s} seed={seed:4d} GPU={gpu} -> {log.name}",
          flush=True)


def main():
    pending = [j for j in JOBS if not is_done(*j)]
    print(f"=== Scheduler start: {len(pending)}/{len(JOBS)} jobs pending ===",
          flush=True)
    for j in pending:
        print(f"  - {j[0]} {j[1]} seed={j[2]}", flush=True)

    while True:
        running = get_running()
        # filter: keep only those whose dirs don't yet have eval json
        # (defensive — sometimes Ultralytics keeps process alive briefly after eval)

        pending = [j for j in JOBS
                   if not is_done(*j)
                   and not any(r["model"] == j[0] and r["ds"] == j[1]
                               and r["seed"] == j[2] for r in running)]

        if not pending and not running:
            print("=== ALL DONE ===", flush=True)
            return

        # Try to launch
        for gpu in GPUS:
            cap = gpu_can_accept(gpu, running)
            if not cap:
                continue
            # Pick highest-priority job that fits
            for i, (model, ds, seed) in enumerate(pending):
                if model in cap:
                    launch(model, ds, seed, gpu)
                    pending.pop(i)
                    time.sleep(20)  # let memory claim before next launch
                    running = get_running()
                    break

        # status snapshot
        n_running = len(running)
        n_pending = len(pending)
        n_done = sum(1 for j in JOBS if is_done(*j))
        print(f"[t+{int(time.time())%100000:5d}] running={n_running} "
              f"pending={n_pending} done={n_done}/12", flush=True)

        time.sleep(POLL)


if __name__ == "__main__":
    main()
