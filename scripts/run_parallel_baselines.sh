#!/bin/bash
# 并行训练 Baseline 模型脚本
# 利用 48GB 显存同时运行多个模型
# 支持多次重复实验 (5次平均)
#
# 使用方法:
#   bash scripts/run_parallel_baselines.sh poppy           # 训练 Poppy (单次)
#   bash scripts/run_parallel_baselines.sh poppy 300 16 5  # 训练 Poppy (5次重复)
#   bash scripts/run_parallel_baselines.sh visdrone        # 训练 VisDrone
#   bash scripts/run_parallel_baselines.sh all 300 16 5    # 训练两个数据集 (5次重复)

set -e

# 参数
DATASET=${1:-poppy}
EPOCHS=${2:-300}
BATCH_SIZE=${3:-16}
NUM_RUNS=${4:-1}  # 重复实验次数，默认1次

# 随机种子列表 (5次实验)
SEEDS=(42 123 456 789 2024)

# 项目目录
cd /root/autodl-fs/poppy

# 设置代理
export https_proxy=http://127.0.0.1:7890
export http_proxy=http://127.0.0.1:7890

# 日志目录
LOG_DIR="outputs/logs"
mkdir -p $LOG_DIR

echo "=========================================="
echo "并行 Baseline 训练"
echo "数据集: $DATASET"
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "重复次数: $NUM_RUNS"
if [ $NUM_RUNS -gt 1 ]; then
    echo "随机种子: ${SEEDS[@]:0:$NUM_RUNS}"
fi
echo "=========================================="

# 函数：训练单个模型 (单次)
train_model() {
    local model=$1
    local dataset=$2
    local seed=${3:-42}
    local run_id=${4:-1}
    
    # 根据是否多次实验决定输出目录名
    if [ $NUM_RUNS -gt 1 ]; then
        local name="${model}_run${run_id}"
    else
        local name="${model}"
    fi
    
    echo "[$(date '+%H:%M:%S')] Starting $model on $dataset (seed=$seed, run=$run_id)..."
    python scripts/train_baseline.py \
        --model $model \
        --dataset $dataset \
        --epochs $EPOCHS \
        --batch-size $BATCH_SIZE \
        --project outputs/baselines/$dataset \
        --name $name \
        --seed $seed \
        2>&1 | tee $LOG_DIR/baseline_${dataset}_${model}_run${run_id}.log
    echo "[$(date '+%H:%M:%S')] Finished $model on $dataset (run=$run_id)"
}

# 函数：并行训练一组模型 (单次实验)
train_group() {
    local dataset=$1
    local seed=$2
    local run_id=$3
    shift 3
    local models=("$@")
    
    echo ""
    echo ">>> 并行训练组: ${models[*]} (run=$run_id, seed=$seed)"
    echo ">>> 预计显存: 根据模型组合"
    echo ""
    
    # 启动所有模型（后台运行）
    local pids=()
    for model in "${models[@]}"; do
        train_model $model $dataset $seed $run_id &
        pids+=($!)
        sleep 5  # 错开启动时间，避免同时加载数据
    done
    
    # 等待所有模型完成
    for pid in "${pids[@]}"; do
        wait $pid
    done
    
    echo ">>> 组完成: ${models[*]}"
}

# 训练单个数据集 (单次实验)
train_dataset_once() {
    local dataset=$1
    local seed=$2
    local run_id=$3
    
    echo ""
    echo "=========================================="
    echo "训练数据集: $dataset (Run $run_id, Seed $seed)"
    echo "=========================================="
    
    # 第一组：小模型 (~20GB)
    # YOLOv8-N(4GB) + YOLOv8-S(6GB) + YOLOv10-S(5GB) + YOLOv11-S(5GB) = ~20GB
    echo ""
    echo "[组1/3] 小模型并行 (预计 ~20GB)"
    train_group $dataset $seed $run_id "yolov8n" "yolov8s" "yolov10s" "yolov11s"
    
    # 第二组：中模型 (~27GB)
    # YOLOv8-M(10GB) + YOLOv10-M(8GB) + YOLOv11-M(9GB) = ~27GB
    echo ""
    echo "[组2/3] 中模型并行 (预计 ~27GB)"
    train_group $dataset $seed $run_id "yolov8m" "yolov10m" "yolov11m"
    
    # 第三组：大模型 (~34GB)
    # RT-DETR-L(14GB) + RT-DETR-X(20GB) = ~34GB
    echo ""
    echo "[组3/3] 大模型并行 (预计 ~34GB)"
    train_group $dataset $seed $run_id "rtdetr-l" "rtdetr-x"
    
    echo ""
    echo "=========================================="
    echo "数据集 $dataset Run $run_id 完成!"
    echo "=========================================="
}

# 训练单个数据集 (支持多次重复)
train_dataset() {
    local dataset=$1
    
    for ((i=1; i<=$NUM_RUNS; i++)); do
        local seed=${SEEDS[$((i-1))]}
        echo ""
        echo "######################################################"
        echo "# 实验 $i / $NUM_RUNS (Seed: $seed)"
        echo "######################################################"
        train_dataset_once $dataset $seed $i
    done
    
    echo ""
    echo "=========================================="
    echo "数据集 $dataset 所有 $NUM_RUNS 次实验完成!"
    echo "=========================================="
}

# 主逻辑
case $DATASET in
    poppy)
        train_dataset poppy
        ;;
    visdrone)
        train_dataset visdrone
        ;;
    all)
        train_dataset poppy
        train_dataset visdrone
        ;;
    *)
        echo "用法: $0 {poppy|visdrone|all} [epochs] [batch_size]"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "所有训练完成!"
echo "结束时间: $(date)"
echo "=========================================="

# ========================================
# 使用训练好的 YOLOv8-S 进行难度分层评估
# ========================================
echo ""
echo "=========================================="
echo "开始难度分层评估 (使用训练好的 YOLOv8-S 作为参考)"
echo "=========================================="

run_stratified_evaluation() {
    local dataset=$1
    
    echo ""
    echo ">>> 评估数据集: $dataset"
    
    if [ $NUM_RUNS -gt 1 ]; then
        # 多次运行：分别评估每次运行
        for ((i=1; i<=$NUM_RUNS; i++)); do
            echo ">>> 评估 Run $i..."
            python scripts/evaluate_with_reference.py \
                --dataset $dataset \
                --run $i \
                2>&1 | tee -a $LOG_DIR/stratified_eval_${dataset}_run${i}.log
        done
    else
        # 单次运行
        python scripts/evaluate_with_reference.py \
            --dataset $dataset \
            2>&1 | tee $LOG_DIR/stratified_eval_${dataset}.log
    fi
    
    echo ">>> $dataset 难度分层评估完成"
}

case $DATASET in
    poppy)
        run_stratified_evaluation poppy
        ;;
    visdrone)
        run_stratified_evaluation visdrone
        ;;
    all)
        run_stratified_evaluation poppy
        run_stratified_evaluation visdrone
        ;;
esac

# ========================================
# 汇总结果
# ========================================
echo ""
echo "=========================================="
echo "汇总实验结果"
echo "=========================================="

case $DATASET in
    poppy)
        python scripts/aggregate_results.py --type baselines --dataset poppy
        ;;
    visdrone)
        python scripts/aggregate_results.py --type baselines --dataset visdrone
        ;;
    all)
        python scripts/aggregate_results.py --type baselines --dataset poppy
        python scripts/aggregate_results.py --type baselines --dataset visdrone
        ;;
esac

echo ""
echo "=========================================="
echo "全部流程完成!"
echo "结束时间: $(date)"
echo "=========================================="
