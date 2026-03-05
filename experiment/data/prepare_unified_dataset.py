"""
统一罂粟数据集预处理脚本

功能：
1. 将三个数据集的标签统一为单一类别 (class 0 = poppy)
2. 处理v4数据集的双类别问题 (class 0, 1 -> class 0)
3. 创建统一的训练/验证/测试集
4. 检测并修复数据泄露问题 (确保同一原始图片的所有增强版本在同一分割中)

使用方法：
    python prepare_unified_dataset.py              # 创建统一数据集
    python prepare_unified_dataset.py --check      # 仅检查数据泄露
    python prepare_unified_dataset.py --fix        # 修复数据泄露
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from collections import defaultdict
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


def get_original_name(filename: str) -> str:
    """
    从增强后的文件名中提取原始图片名称
    
    Roboflow 增强文件命名格式: original_name.rf.xxxxx.jpg
    例如: IMG_1234.rf.abc123.jpg -> IMG_1234
    
    Args:
        filename: 文件名 (不含扩展名)
    
    Returns:
        原始图片名称
    """
    parts = filename.split('.rf.')
    return parts[0]


def check_data_leakage(data_path: Path = None) -> dict:
    """
    检查数据集是否存在数据泄露问题
    
    数据泄露: 同一原始图片的不同增强版本出现在不同的数据分割中
    
    Args:
        data_path: 数据集路径，默认为 UNIFIED_PATH
    
    Returns:
        包含泄露信息的字典
    """
    if data_path is None:
        data_path = UNIFIED_PATH
    
    print("=" * 60)
    print("数据泄露检查")
    print("=" * 60)
    
    # 收集每个分割中的原始图片名称
    splits_originals = {
        'train': set(),
        'valid': set(),
        'test': set()
    }
    
    splits_counts = {
        'train': 0,
        'valid': 0,
        'test': 0
    }
    
    for split in ['train', 'valid', 'test']:
        images_dir = data_path / split / "images"
        if not images_dir.exists():
            print(f"警告: {images_dir} 不存在")
            continue
        
        for img_path in images_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                original_name = get_original_name(img_path.stem)
                splits_originals[split].add(original_name)
                splits_counts[split] += 1
    
    # 计算交集
    train_valid_overlap = splits_originals['train'] & splits_originals['valid']
    train_test_overlap = splits_originals['train'] & splits_originals['test']
    valid_test_overlap = splits_originals['valid'] & splits_originals['test']
    
    total_overlap = len(train_valid_overlap) + len(train_test_overlap) + len(valid_test_overlap)
    
    print(f"\n数据集路径: {data_path}")
    print(f"\n图片统计:")
    print(f"  Train: {splits_counts['train']} 张 ({len(splits_originals['train'])} 个原始图片)")
    print(f"  Valid: {splits_counts['valid']} 张 ({len(splits_originals['valid'])} 个原始图片)")
    print(f"  Test:  {splits_counts['test']} 张 ({len(splits_originals['test'])} 个原始图片)")
    
    print(f"\n数据泄露检查:")
    print(f"  Train ∩ Valid: {len(train_valid_overlap)} 个原始图片")
    print(f"  Train ∩ Test:  {len(train_test_overlap)} 个原始图片")
    print(f"  Valid ∩ Test:  {len(valid_test_overlap)} 个原始图片")
    
    if total_overlap == 0:
        print("\n✅ 检查通过: 没有数据泄露!")
    else:
        print(f"\n❌ 检测到数据泄露: {total_overlap} 个原始图片跨分割出现")
        print("   建议运行: python prepare_unified_dataset.py --fix")
    
    return {
        'has_leakage': total_overlap > 0,
        'train_valid_overlap': train_valid_overlap,
        'train_test_overlap': train_test_overlap,
        'valid_test_overlap': valid_test_overlap,
        'splits_originals': splits_originals,
        'splits_counts': splits_counts
    }


def fix_data_leakage(data_path: Path = None, train_ratio: float = 0.7, 
                     val_ratio: float = 0.15, seed: int = 42):
    """
    修复数据泄露问题
    
    原理: 按原始图片重新划分数据集，确保同一原始图片的所有增强版本
          都在同一个分割中
    
    Args:
        data_path: 数据集路径，默认为 UNIFIED_PATH
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seed: 随机种子，确保可重复性
    """
    if data_path is None:
        data_path = UNIFIED_PATH
    
    print("=" * 60)
    print("修复数据泄露")
    print("=" * 60)
    
    # 1. 收集所有图片及其原始名称
    print("\n步骤 1: 收集所有图片...")
    all_images = defaultdict(list)  # {原始名称: [图片路径列表]}
    
    for split in ['train', 'valid', 'test']:
        images_dir = data_path / split / "images"
        if not images_dir.exists():
            continue
        
        for img_path in images_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                original_name = get_original_name(img_path.stem)
                all_images[original_name].append(img_path)
    
    total_originals = len(all_images)
    total_images = sum(len(v) for v in all_images.values())
    print(f"  找到 {total_originals} 个原始图片，共 {total_images} 张图片")
    
    # 2. 随机划分原始图片
    print("\n步骤 2: 重新划分原始图片...")
    random.seed(seed)
    original_names = list(all_images.keys())
    random.shuffle(original_names)
    
    n_train = int(total_originals * train_ratio)
    n_val = int(total_originals * val_ratio)
    
    new_splits = {
        'train': set(original_names[:n_train]),
        'valid': set(original_names[n_train:n_train + n_val]),
        'test': set(original_names[n_train + n_val:])
    }
    
    print(f"  Train: {len(new_splits['train'])} 个原始图片")
    print(f"  Valid: {len(new_splits['valid'])} 个原始图片")
    print(f"  Test:  {len(new_splits['test'])} 个原始图片")
    
    # 3. 创建临时目录并复制文件
    print("\n步骤 3: 重新组织文件...")
    temp_path = data_path.parent / "poppy_unified_temp"
    if temp_path.exists():
        shutil.rmtree(temp_path)
    
    new_counts = {'train': 0, 'valid': 0, 'test': 0}
    
    for split, originals in new_splits.items():
        (temp_path / split / "images").mkdir(parents=True, exist_ok=True)
        (temp_path / split / "labels").mkdir(parents=True, exist_ok=True)
        
        for original_name in originals:
            for img_path in all_images[original_name]:
                # 复制图片
                dest_img = temp_path / split / "images" / img_path.name
                shutil.copy2(img_path, dest_img)
                
                # 复制标签
                label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
                if label_path.exists():
                    dest_label = temp_path / split / "labels" / label_path.name
                    shutil.copy2(label_path, dest_label)
                
                new_counts[split] += 1
    
    print(f"  复制完成:")
    print(f"    Train: {new_counts['train']} 张")
    print(f"    Valid: {new_counts['valid']} 张")
    print(f"    Test:  {new_counts['test']} 张")
    
    # 4. 替换原数据集
    print("\n步骤 4: 替换原数据集...")
    
    # 删除原分割目录
    for split in ['train', 'valid', 'test']:
        split_dir = data_path / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
    
    # 移动新分割
    for split in ['train', 'valid', 'test']:
        shutil.move(temp_path / split, data_path / split)
    
    # 清理临时目录
    if temp_path.exists():
        shutil.rmtree(temp_path)
    
    # 5. 更新 data.yaml
    data_yaml = {
        'path': str(data_path),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 1,
        'names': ['poppy'],
    }
    
    with open(data_path / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print("\n步骤 5: 验证修复结果...")
    result = check_data_leakage(data_path)
    
    if not result['has_leakage']:
        print("\n" + "=" * 60)
        print("✅ 数据泄露修复完成!")
        print("=" * 60)
    else:
        print("\n❌ 修复失败，仍存在数据泄露")


def main():
    parser = argparse.ArgumentParser(description='统一罂粟数据集预处理工具')
    parser.add_argument('--check', action='store_true', 
                        help='仅检查数据泄露，不做修改')
    parser.add_argument('--fix', action='store_true',
                        help='修复数据泄露问题')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                        help='训练集比例 (默认: 0.7)')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                        help='验证集比例 (默认: 0.15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    
    args = parser.parse_args()
    
    if args.check:
        # 仅检查数据泄露
        check_data_leakage()
    elif args.fix:
        # 修复数据泄露
        fix_data_leakage(
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed
        )
    else:
        # 创建统一数据集
        create_unified_dataset()


if __name__ == "__main__":
    main()
