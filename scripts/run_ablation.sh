#!/bin/bash
# =============================================================
# 消融实验并行启动脚本
# 24 runs = 12 Poppy (GPU 0-5) + 12 VisDrone (GPU 6-9)
# 预计 wall-clock 时间: ~7 小时
#
# 调度策略:
#   GPU 0-5 : 每张跑 2 个 Poppy  job (顺序)  2×3.3h = 6.6h
#   GPU 6-9 : 每张跑 3 个 VisDrone job (顺序)  3×2.3h = 6.9h
#
# 用法: bash scripts/run_ablation.sh
#       nohup bash scripts/run_ablation.sh > outputs/ablation/logs/master.log 2>&1 &
# =============================================================

set -e
cd "$(dirname "$0")/.."   # 确保在项目根目录执行

LOG_DIR="outputs/ablation/logs"
mkdir -p "$LOG_DIR"

MASTER_LOG="$LOG_DIR/master.log"

# 公共超参（与主实验保持一致）
COMMON="--epochs 300 --batch-size 16 --patience 50
        --eval-interval 10 --save-period 50 --workers 4"

# 时间戳函数
ts() { date '+%H:%M:%S'; }

# ─── 核心函数：在指定 GPU 上跑一个 job ───────────────────────
run_job() {
    local gpu=$1
    local tag=$2       # 消融标签 (输出目录名)
    local extra=$3     # 额外参数
    local ds=$4        # poppy / visdrone
    local seed=$5
    local run=$6       # run 编号 (对应 seed 序号)

    local log="$LOG_DIR/${tag}_${ds}_run${run}.log"
    local label="GPU$gpu | $tag | $ds | seed=$seed"

    echo "[$(ts)] START  $label" | tee -a "$MASTER_LOG"

    CUDA_VISIBLE_DEVICES=$gpu python scripts/train_iacd.py \
        --dataset "$ds" \
        --seed    "$seed" \
        --run     "$run" \
        --ablation "$tag" \
        $extra \
        $COMMON \
        > "$log" 2>&1

    local code=$?
    if [ $code -eq 0 ]; then
        echo "[$(ts)]  DONE  $label" | tee -a "$MASTER_LOG"
    else
        echo "[$(ts)]  FAIL  $label  (exit=$code)" | tee -a "$MASTER_LOG"
    fi
}

echo "============================================" | tee -a "$MASTER_LOG"
echo "[$(ts)] 消融实验启动 — 24 runs / 10 GPUs" | tee -a "$MASTER_LOG"
echo "  Poppy   : GPUs 0-5  (2 jobs/GPU, ~6.6h)" | tee -a "$MASTER_LOG"
echo "  VisDrone: GPUs 6-9  (3 jobs/GPU, ~6.9h)" | tee -a "$MASTER_LOG"
echo "============================================" | tee -a "$MASTER_LOG"

# ─────────────────────────────────────────────────────────────
# POPPY  (12 jobs, GPU 0-5, 2 jobs per GPU)
# ─────────────────────────────────────────────────────────────

# GPU 0 — wo_env_analyzer: seed 42, 123
( run_job 0 wo_env_analyzer "--no-env-analyzer" poppy  42 1
  run_job 0 wo_env_analyzer "--no-env-analyzer" poppy 123 2 ) &

# GPU 1 — wo_env_analyzer: seed 456  +  wo_blind_predictor: seed 42
( run_job 1 wo_env_analyzer    "--no-env-analyzer"    poppy 456 3
  run_job 1 wo_blind_predictor "--no-blind-predictor" poppy  42 1 ) &

# GPU 2 — wo_blind_predictor: seed 123, 456
( run_job 2 wo_blind_predictor "--no-blind-predictor" poppy 123 2
  run_job 2 wo_blind_predictor "--no-blind-predictor" poppy 456 3 ) &

# GPU 3 — t1: seed 42, 123
( run_job 3 t1 "--n-rounds 1" poppy  42 1
  run_job 3 t1 "--n-rounds 1" poppy 123 2 ) &

# GPU 4 — t1: seed 456  +  alpha10: seed 42
( run_job 4 t1     "--n-rounds 1"     poppy 456 3
  run_job 4 alpha10 "--max-alpha 0.10" poppy  42 1 ) &

# GPU 5 — alpha10: seed 123, 456
( run_job 5 alpha10 "--max-alpha 0.10" poppy 123 2
  run_job 5 alpha10 "--max-alpha 0.10" poppy 456 3 ) &

# ─────────────────────────────────────────────────────────────
# VISDRONE  (12 jobs, GPU 6-9, 3 jobs per GPU)
# ─────────────────────────────────────────────────────────────

# GPU 6 — wo_env_analyzer: seed 42, 123, 456
( run_job 6 wo_env_analyzer "--no-env-analyzer" visdrone  42 1
  run_job 6 wo_env_analyzer "--no-env-analyzer" visdrone 123 2
  run_job 6 wo_env_analyzer "--no-env-analyzer" visdrone 456 3 ) &

# GPU 7 — wo_blind_predictor: seed 42, 123, 456
( run_job 7 wo_blind_predictor "--no-blind-predictor" visdrone  42 1
  run_job 7 wo_blind_predictor "--no-blind-predictor" visdrone 123 2
  run_job 7 wo_blind_predictor "--no-blind-predictor" visdrone 456 3 ) &

# GPU 8 — t1: seed 42, 123, 456
( run_job 8 t1 "--n-rounds 1" visdrone  42 1
  run_job 8 t1 "--n-rounds 1" visdrone 123 2
  run_job 8 t1 "--n-rounds 1" visdrone 456 3 ) &

# GPU 9 — alpha10: seed 42, 123, 456
( run_job 9 alpha10 "--max-alpha 0.10" visdrone  42 1
  run_job 9 alpha10 "--max-alpha 0.10" visdrone 123 2
  run_job 9 alpha10 "--max-alpha 0.10" visdrone 456 3 ) &

# ─────────────────────────────────────────────────────────────
echo "[$(ts)] 所有进程已在后台启动，等待完成..." | tee -a "$MASTER_LOG"
wait
echo "============================================" | tee -a "$MASTER_LOG"
echo "[$(ts)] 全部完成！运行结果汇总:" | tee -a "$MASTER_LOG"
echo "============================================" | tee -a "$MASTER_LOG"

# 完成后自动汇总结果
python scripts/collect_ablation_results.py | tee -a "$MASTER_LOG"
