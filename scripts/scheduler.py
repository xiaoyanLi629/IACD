#!/usr/bin/env python3
"""
IACD Job Scheduler
- Monitors running jobs, launches pending jobs when slots open
- Checks completion via evaluation_summary.json
- Checks running state via process list (no duplicate launches)
- Max MAX_PARALLEL jobs at a time
"""
import subprocess, time, os, sys
from pathlib import Path

PROJECT = Path(__file__).parent.parent
MAX_PARALLEL = 4
POLL_INTERVAL = 120  # seconds between checks

# Full job queue in order: (dataset, seed, run)
# Poppy run1-4 are already running externally — scheduler will detect them
QUEUE = [
    ("poppy",    2024, 5),
    ("visdrone",   42, 1),
    ("visdrone",  123, 2),
    ("visdrone",  456, 3),
    ("visdrone",  789, 4),
    ("visdrone", 2024, 5),
]

def is_done(dataset, run):
    p = PROJECT / "outputs" / "iacd" / dataset / f"iacd_run{run}" / "evaluation_summary.json"
    return p.exists()

def is_running(dataset, run):
    """Check if a specific job is in the process list."""
    result = subprocess.run(
        ["pgrep", "-f", f"train_iacd.py --dataset {dataset} --seed"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return False
    # More specific: check stdout log for the run number
    # (multiple runs of same dataset can be running)
    for pid in result.stdout.strip().split():
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b'\x00', b' ').decode()
            if f"--run {run} " in cmdline or cmdline.endswith(f"--run {run}"):
                return True
        except:
            pass
    return False

def count_all_running():
    """Count only main train_iacd.py processes (not dataloader workers).
    Workers have a train_iacd.py process as their parent; main processes do not.
    """
    result = subprocess.run(
        ["pgrep", "-f", "train_iacd.py"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return 0
    all_pids = set(result.stdout.strip().split())
    count = 0
    for pid in all_pids:
        try:
            ppid = Path(f"/proc/{pid}/status").read_text()
            ppid = next(l.split()[1] for l in ppid.splitlines() if l.startswith("PPid:"))
            if ppid not in all_pids:  # parent is NOT a train_iacd process → main process
                count += 1
        except:
            pass
    return count

def launch(dataset, seed, run):
    log = PROJECT / "outputs" / "iacd" / dataset / f"run{run}_stdout.log"
    (PROJECT / "outputs" / "iacd" / dataset).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "scripts/train_iacd.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--run", str(run),
        "--workers", "4",
    ]
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=f, cwd=str(PROJECT))
    return proc.pid

def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

log("=== IACD Scheduler started ===")
log(f"Queue: {len(QUEUE)} pending jobs, max {MAX_PARALLEL} parallel")
for ds, seed, run in QUEUE:
    log(f"  {ds} run{run} (seed={seed})")

while True:
    running_total = count_all_running()
    log(f"Running: {running_total}/{MAX_PARALLEL}")

    pending = []
    for (ds, seed, run) in QUEUE:
        if is_done(ds, run):
            log(f"  ✓ {ds} run{run} — DONE")
        elif is_running(ds, run):
            log(f"  ⟳ {ds} run{run} — running")
        else:
            pending.append((ds, seed, run))
            log(f"  · {ds} run{run} — pending")

    # Launch jobs to fill available slots
    launched = 0
    for (ds, seed, run) in pending:
        running_total = count_all_running()
        if running_total >= MAX_PARALLEL:
            break
        pid = launch(ds, seed, run)
        log(f"  ▶ Launched {ds} run{run} (seed={seed}) PID={pid}")
        launched += 1
        time.sleep(15)  # stagger launches to avoid simultaneous baseline evals

    # Check if everything is done
    all_done = all(is_done(ds, run) for ds, seed, run in QUEUE)
    # Also check if Poppy run1-4 are done (not in queue but tracked)
    poppy_done = all(is_done("poppy", r) for r in [1,2,3,4])
    if all_done and poppy_done and count_all_running() == 0:
        log("All jobs complete! Scheduler exiting.")
        break

    if launched == 0 and count_all_running() == 0 and not all_done:
        log("WARNING: No jobs running but queue not empty — possible issue")

    time.sleep(POLL_INTERVAL)
