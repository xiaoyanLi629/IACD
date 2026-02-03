"""
统一罂粟数据集预处理脚本

功能：
1. 将三个数据集的标签统一为单一类别 (class 0 = poppy)
2. 处理v4数据集的双类别问题 (class 0, 1 -> class 0)
3. 创建统一的训练/验证/测试集

使用方法：
    python prepare_unified_dataset.py
"""

import os
import shutil
from pathlib import Path
import yaml

# 数据集根目录
DATA_ROOT = Path("/root/autodl-fs/poppy/experiment/data")

# 原始数据集路径
DATASETS = {
    'v1i': DATA_ROOT / "poppy.v1i.yolov11",
    'v2i': DATA_ROOT / "poppy.v2i.yolov11",
    'v4': DATA_ROOT / "poppy.v4-poppy.yolov11",
}

# 统一数据集输出路径
UNIFIED_PATH = DATA_ROOT / "poppy_unified"


def convert_label_file(src_path: Path, dst_path: Path, class_mapping: dict):
    """
    转换标签文件，统一类别ID
    
    Args:
        src_path: 源标签文件路径
        dst_path: 目标标签文件路径
        class_mapping: 类别映射字典 {原始类别: 新类别}
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(src_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split()
        if len(parts) >= 5:
            original_class = int(parts[0])
            new_class = class_mapping.get(original_class, 0)
            parts[0] = str(new_class)
            new_lines.append(' '.join(parts) + '\n')
    
    with open(dst_path, 'w') as f:
        f.writelines(new_lines)
    
    return len(new_lines) > 0  # 返回是否有有效标注


def process_dataset(dataset_name: str, src_path: Path, dst_path: Path, 
                    class_mapping: dict, split: str):
    """
    处理单个数据集的单个分割
    
    Args:
        dataset_name: 数据集名称 (v1i, v2i, v4)
        src_path: 源数据集路径
        dst_path: 目标统一数据集路径
        class_mapping: 类别映射
        split: 数据分割 (train, valid, test)
    """
    src_images = src_path / split / "images"
    src_labels = src_path / split / "labels"
    
    dst_images = dst_path / split / "images"
    dst_labels = dst_path / split / "labels"
    
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)
    
    processed = 0
    skipped_empty = 0
    
    for img_file in src_images.glob("*"):
        if img_file.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue
        
        # 对应的标签文件
        label_file = src_labels / (img_file.stem + ".txt")
        
        # 生成唯一的文件名 (添加数据集前缀避免冲突)
        new_name = f"{dataset_name}_{img_file.name}"
        new_label_name = f"{dataset_name}_{img_file.stem}.txt"
        
        # 复制图像
        shutil.copy2(img_file, dst_images / new_name)
        
        # 转换并复制标签
        if label_file.exists():
            has_annotations = convert_label_file(
                label_file, 
                dst_labels / new_label_name,
                class_mapping
            )
            if has_annotations:
                processed += 1
            else:
                skipped_empty += 1
                # 保留空标签文件作为负样本
                (dst_labels / new_label_name).touch()
        else:
            # 创建空标签文件
            (dst_labels / new_label_name).touch()
            skipped_empty += 1
    
    return processed, skipped_empty


def create_unified_dataset():
    """创建统一的数据集"""
    
    print("=" * 60)
    print("开始创建统一罂粟数据集")
    print("=" * 60)
    
    # 清理旧的统一数据集
    if UNIFIED_PATH.exists():
        print(f"删除旧的统一数据集: {UNIFIED_PATH}")
        shutil.rmtree(UNIFIED_PATH)
    
    UNIFIED_PATH.mkdir(parents=True)
    
    # 类别映射配置
    class_mappings = {
        'v1i': {0: 0},        # poppy -> poppy
        'v2i': {0: 0},        # poppy-opium -> poppy
        'v4': {0: 0, 1: 0},   # poppy flower, poppy unbloomed -> poppy
    }
    
    total_stats = {'train': 0, 'valid': 0, 'test': 0}
    empty_stats = {'train': 0, 'valid': 0, 'test': 0}
    
    for dataset_name, src_path in DATASETS.items():
        print(f"\n处理数据集: {dataset_name}")
        print("-" * 40)
        
        for split in ['train', 'valid', 'test']:
            processed, skipped = process_dataset(
                dataset_name,
                src_path,
                UNIFIED_PATH,
                class_mappings[dataset_name],
                split
            )
            total_stats[split] += processed + skipped
            empty_stats[split] += skipped
            print(f"  {split}: {processed} 有标注, {skipped} 空标注")
    
    # 创建data.yaml
    data_yaml = {
        'path': str(UNIFIED_PATH),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 1,
        'names': ['poppy'],
    }
    
    with open(UNIFIED_PATH / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print("\n" + "=" * 60)
    print("统一数据集创建完成!")
    print("=" * 60)
    print(f"\n输出路径: {UNIFIED_PATH}")
    print(f"\n数据统计:")
    print(f"  训练集: {total_stats['train']} 张 (其中 {empty_stats['train']} 张无标注)")
    print(f"  验证集: {total_stats['valid']} 张 (其中 {empty_stats['valid']} 张无标注)")
    print(f"  测试集: {total_stats['test']} 张 (其中 {empty_stats['test']} 张无标注)")
    print(f"\n配置文件: {UNIFIED_PATH / 'data.yaml'}")


if __name__ == "__main__":
    create_unified_dataset()
