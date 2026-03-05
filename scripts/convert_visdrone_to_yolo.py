#!/usr/bin/env python3
"""
Convert VisDrone annotations to YOLO format.

VisDrone format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
YOLO format: <class_id> <x_center> <y_center> <width> <height> (normalized)

VisDrone categories:
0: ignored regions
1: pedestrian
2: people
3: bicycle
4: car
5: van
6: truck
7: tricycle
8: awning-tricycle
9: bus
10: motor
11: others
"""

import os
import sys
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import shutil


def convert_visdrone_to_yolo(visdrone_root, output_root):
    """Convert VisDrone dataset to YOLO format."""
    
    visdrone_root = Path(visdrone_root)
    output_root = Path(output_root)
    
    # Define splits
    splits = {
        'train': visdrone_root / 'VisDrone2019-DET-train',
        'val': visdrone_root / 'VisDrone2019-DET-val',
        'test': visdrone_root,  # test-dev is in root
    }
    
    # VisDrone class mapping (keep all 10 valid classes)
    # 0: ignored -> skip
    # 1-10: valid classes -> 0-9 in YOLO
    class_names = [
        'pedestrian', 'people', 'bicycle', 'car', 'van',
        'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor'
    ]
    
    for split_name, split_path in splits.items():
        print(f"\nProcessing {split_name} split...")
        
        if split_name == 'test':
            img_dir = split_path / 'images'
            ann_dir = split_path / 'annotations'
        else:
            img_dir = split_path / 'images'
            ann_dir = split_path / 'annotations'
        
        if not img_dir.exists():
            print(f"  Skipping {split_name}: {img_dir} not found")
            continue
            
        # Create output directories
        out_img_dir = output_root / split_name / 'images'
        out_label_dir = output_root / split_name / 'labels'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_label_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all images
        images = list(img_dir.glob('*.jpg'))
        print(f"  Found {len(images)} images")
        
        converted = 0
        skipped = 0
        
        for img_path in tqdm(images, desc=f"  Converting {split_name}"):
            # Get annotation file
            ann_path = ann_dir / (img_path.stem + '.txt')
            
            if not ann_path.exists():
                skipped += 1
                continue
            
            # Get image size
            try:
                with Image.open(img_path) as img:
                    img_w, img_h = img.size
            except Exception as e:
                print(f"  Error reading {img_path}: {e}")
                skipped += 1
                continue
            
            # Read annotations
            yolo_labels = []
            with open(ann_path, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) < 8:
                        continue
                    
                    bbox_left = float(parts[0])
                    bbox_top = float(parts[1])
                    bbox_width = float(parts[2])
                    bbox_height = float(parts[3])
                    # score = float(parts[4])  # not used
                    category = int(parts[5])
                    # truncation = int(parts[6])  # not used
                    # occlusion = int(parts[7])  # not used
                    
                    # Skip ignored regions (category 0) and others (category 11)
                    if category == 0 or category == 11:
                        continue
                    
                    # Convert to YOLO format (0-indexed class)
                    class_id = category - 1  # 1-10 -> 0-9
                    
                    # Calculate center and normalize
                    x_center = (bbox_left + bbox_width / 2) / img_w
                    y_center = (bbox_top + bbox_height / 2) / img_h
                    w_norm = bbox_width / img_w
                    h_norm = bbox_height / img_h
                    
                    # Clamp values to [0, 1]
                    x_center = max(0, min(1, x_center))
                    y_center = max(0, min(1, y_center))
                    w_norm = max(0, min(1, w_norm))
                    h_norm = max(0, min(1, h_norm))
                    
                    yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
            
            # Copy image
            shutil.copy2(img_path, out_img_dir / img_path.name)
            
            # Write YOLO labels
            label_path = out_label_dir / (img_path.stem + '.txt')
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_labels))
            
            converted += 1
        
        print(f"  Converted: {converted}, Skipped: {skipped}")
    
    # Create data.yaml
    yaml_content = f"""# VisDrone dataset in YOLO format
path: {output_root}
train: train/images
val: val/images
test: test/images

# Classes
nc: 10
names: {class_names}
"""
    
    with open(output_root / 'data.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"\nDataset converted successfully!")
    print(f"Output: {output_root}")


if __name__ == '__main__':
    visdrone_root = '/root/autodl-fs/poppy/experiment/data/VisDrone'
    output_root = '/root/autodl-fs/poppy/experiment/data/visdrone_yolo'
    
    convert_visdrone_to_yolo(visdrone_root, output_root)
