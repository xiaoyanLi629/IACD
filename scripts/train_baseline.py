#!/usr/bin/env python
"""
Train baseline models (YOLOv8, YOLOv11, etc.) for comparison.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ultralytics import YOLO


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train baseline models')
    
    parser.add_argument('--model', type=str, default='yolov8s',
                       choices=['yolov8n', 'yolov8s', 'yolov8m',
                               'yolov11n', 'yolov11s', 'yolov11m', 'yolov11l', 'yolov11x',
                               'yolov10n', 'yolov10s', 'yolov10m',
                               'rtdetr-l', 'rtdetr-x'],
                       help='Model to train')
    parser.add_argument('--dataset', type=str, default='poppy',
                       choices=['poppy', 'visdrone'],
                       help='Dataset to use')
    parser.add_argument('--epochs', type=int, default=300,
                       help='Number of epochs (default: 300 for full training)')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Image size')
    parser.add_argument('--device', type=str, default='0',
                       help='Device to use (0, 1, cpu)')
    parser.add_argument('--project', type=str, default=None,
                       help='Project directory')
    parser.add_argument('--name', type=str, default=None,
                       help='Experiment name')
    parser.add_argument('--resume', action='store_true',
                       help='Resume training')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()


def get_data_yaml(dataset):
    """Get data.yaml path for dataset."""
    if dataset == 'poppy':
        return '/root/autodl-fs/poppy/experiment/data/poppy_unified/data.yaml'
    elif dataset == 'visdrone':
        return '/root/autodl-fs/poppy/experiment/data/VisDrone/data.yaml'
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def compute_iou(box1, box2):
    """Compute IoU between two boxes in xyxy format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def compute_ap_per_image(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """
    Compute AP for a single image.
    
    Args:
        pred_boxes: Predicted boxes (N, 4) in xyxy format
        pred_scores: Prediction confidence scores (N,)
        gt_boxes: Ground truth boxes (M, 4) in xyxy format
        iou_threshold: IoU threshold for matching
    
    Returns:
        dict with TP, FP, FN, precision, recall, AP
    """
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return {
            'tp': 0, 'fp': 0, 'fn': 0,
            'precision': 1.0, 'recall': 1.0, 'ap': 1.0,
            'num_predictions': 0, 'num_gt': 0
        }
    
    if len(pred_boxes) == 0:
        return {
            'tp': 0, 'fp': 0, 'fn': len(gt_boxes),
            'precision': 0.0, 'recall': 0.0, 'ap': 0.0,
            'num_predictions': 0, 'num_gt': len(gt_boxes)
        }
    
    if len(gt_boxes) == 0:
        return {
            'tp': 0, 'fp': len(pred_boxes), 'fn': 0,
            'precision': 0.0, 'recall': 1.0, 'ap': 0.0,
            'num_predictions': len(pred_boxes), 'num_gt': 0
        }
    
    # Sort predictions by confidence
    sorted_indices = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[sorted_indices]
    pred_scores = pred_scores[sorted_indices]
    
    # Track which GT boxes have been matched
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)
    
    tp = 0
    fp = 0
    
    precisions = []
    recalls = []
    
    for i, pred_box in enumerate(pred_boxes):
        # Find best matching GT box
        best_iou = 0
        best_gt_idx = -1
        
        for j, gt_box in enumerate(gt_boxes):
            if gt_matched[j]:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j
        
        if best_iou >= iou_threshold:
            tp += 1
            gt_matched[best_gt_idx] = True
        else:
            fp += 1
        
        # Compute precision and recall at this point
        precision = tp / (tp + fp)
        recall = tp / len(gt_boxes)
        precisions.append(precision)
        recalls.append(recall)
    
    fn = len(gt_boxes) - tp
    
    # Compute AP using 11-point interpolation
    ap = 0
    for t in np.arange(0, 1.1, 0.1):
        prec_at_recall = [p for p, r in zip(precisions, recalls) if r >= t]
        if prec_at_recall:
            ap += max(prec_at_recall) / 11
    
    final_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    final_recall = tp / len(gt_boxes) if len(gt_boxes) > 0 else 0
    
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': final_precision,
        'recall': final_recall,
        'ap': ap,
        'num_predictions': len(pred_boxes),
        'num_gt': len(gt_boxes)
    }


def evaluate_per_image(model, data_yaml, split='test', imgsz=640, conf_thresh=0.25, iou_thresh=0.5):
    """
    Evaluate model and compute metrics for each image.
    
    Returns:
        DataFrame with per-image metrics
    """
    import yaml
    from PIL import Image
    
    # Load data config
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Get data root (use 'path' from yaml if available)
    if 'path' in data_config:
        data_root = Path(data_config['path'])
    else:
        data_root = Path(data_yaml).parent
    
    # Get image directory based on split
    if split == 'test':
        img_rel_path = data_config.get('test', 'test/images')
    elif split == 'val':
        img_rel_path = data_config.get('val', 'valid/images')
    else:
        img_rel_path = data_config.get('train', 'train/images')
    
    img_dir = data_root / img_rel_path
    
    # Handle case where img_rel_path doesn't include 'images'
    if not img_dir.exists():
        img_dir = data_root / split / 'images'
    if not img_dir.exists():
        img_dir = data_root / 'valid' / 'images'  # Try 'valid' for 'val'
    if not img_dir.exists():
        img_dir = data_root / split
    
    # Get label directory (parallel to images)
    label_dir = img_dir.parent / 'labels'
    
    print(f"Image directory: {img_dir}")
    print(f"Label directory: {label_dir}")
    
    # Get all images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(img_dir.glob(f'*{ext}')))
        image_files.extend(list(img_dir.glob(f'*{ext.upper()}')))
    
    image_files = sorted(image_files)
    print(f"Found {len(image_files)} images")
    
    results = []
    
    for img_path in tqdm(image_files, desc='Evaluating per image'):
        # Get corresponding label file
        label_path = label_dir / (img_path.stem + '.txt')
        
        # Load ground truth
        gt_boxes = []
        gt_classes = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        # YOLO format: x_center, y_center, width, height (normalized)
                        x_c, y_c, w, h = map(float, parts[1:5])
                        gt_classes.append(cls)
                        gt_boxes.append([x_c, y_c, w, h])
        
        # Get image size for denormalization
        img = Image.open(img_path)
        img_w, img_h = img.size
        
        # Convert GT boxes to xyxy format (absolute coordinates)
        gt_boxes_xyxy = []
        for box in gt_boxes:
            x_c, y_c, w, h = box
            x1 = (x_c - w/2) * img_w
            y1 = (y_c - h/2) * img_h
            x2 = (x_c + w/2) * img_w
            y2 = (y_c + h/2) * img_h
            gt_boxes_xyxy.append([x1, y1, x2, y2])
        gt_boxes_xyxy = np.array(gt_boxes_xyxy) if gt_boxes_xyxy else np.array([]).reshape(0, 4)
        
        # Run inference
        pred_results = model.predict(str(img_path), imgsz=imgsz, conf=conf_thresh, verbose=False)
        
        # Extract predictions
        pred_boxes = []
        pred_scores = []
        pred_classes = []
        
        if len(pred_results) > 0 and pred_results[0].boxes is not None:
            boxes = pred_results[0].boxes
            pred_boxes = boxes.xyxy.cpu().numpy()  # Already in xyxy format
            pred_scores = boxes.conf.cpu().numpy()
            pred_classes = boxes.cls.cpu().numpy().astype(int)
        
        pred_boxes = np.array(pred_boxes) if len(pred_boxes) > 0 else np.array([]).reshape(0, 4)
        pred_scores = np.array(pred_scores) if len(pred_scores) > 0 else np.array([])
        
        # Compute per-image metrics
        metrics = compute_ap_per_image(pred_boxes, pred_scores, gt_boxes_xyxy, iou_threshold=iou_thresh)
        
        # Compute F1 score
        if metrics['precision'] + metrics['recall'] > 0:
            f1 = 2 * metrics['precision'] * metrics['recall'] / (metrics['precision'] + metrics['recall'])
        else:
            f1 = 0.0
        
        results.append({
            'image_path': str(img_path),
            'image_name': img_path.name,
            'image_width': img_w,
            'image_height': img_h,
            'num_gt': metrics['num_gt'],
            'num_predictions': metrics['num_predictions'],
            'tp': metrics['tp'],
            'fp': metrics['fp'],
            'fn': metrics['fn'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': f1,
            'ap': metrics['ap'],
        })
    
    df = pd.DataFrame(results)
    return df


def main():
    """Main training function."""
    args = parse_args()
    
    # Get model path - prefer local checkpoints
    model_name = args.model
    if not model_name.endswith('.pt'):
        model_name = model_name + '.pt'
    
    # Model name mapping (argument name -> actual filename)
    # YOLOv11 files are named 'yolo11*.pt' not 'yolov11*.pt'
    model_name_mapping = {
        'yolov11n.pt': 'yolo11n.pt',
        'yolov11s.pt': 'yolo11s.pt',
        'yolov11m.pt': 'yolo11m.pt',
        'yolov11l.pt': 'yolo11l.pt',
        'yolov11x.pt': 'yolo11x.pt',
    }
    local_model_name = model_name_mapping.get(model_name, model_name)
    
    # Check if model exists in local checkpoints directory
    checkpoints_dir = Path('/root/autodl-fs/poppy/checkpoints/baselines')
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    local_checkpoint = checkpoints_dir / local_model_name
    
    if local_checkpoint.exists():
        model_path = str(local_checkpoint)
        print(f"Using local checkpoint: {model_path}")
    else:
        # Download model and move to checkpoints directory
        print(f"Local checkpoint not found, downloading: {model_name}")
        
        # Download using Ultralytics (downloads to current directory)
        model = YOLO(model_name)
        
        # Move downloaded model to checkpoints directory
        downloaded_path = Path(model_name)
        if downloaded_path.exists():
            import shutil
            shutil.move(str(downloaded_path), str(local_checkpoint))
            print(f"Moved downloaded model to: {local_checkpoint}")
            model_path = str(local_checkpoint)
            # Reload from new location
            model = YOLO(model_path)
        else:
            model_path = model_name
    
    print("=" * 60)
    print(f"Training {args.model} on {args.dataset}")
    print("=" * 60)
    
    # Load model from local checkpoint (if not already loaded)
    if 'model' not in locals():
        model = YOLO(model_path)
    
    # Get data yaml
    data_yaml = get_data_yaml(args.dataset)
    
    # Set project and name
    if args.project is None:
        args.project = f'/root/autodl-fs/poppy/outputs/baselines/{args.dataset}'
    if args.name is None:
        args.name = args.model
    
    # Train
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        seed=args.seed,
        # Additional settings
        patience=50,
        save=True,
        save_period=10,
        plots=True,
        val=True,
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )
    
    print("\nTraining complete!")
    print(f"Results saved to: {args.project}/{args.name}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    metrics = model.val(data=data_yaml, split='test')
    
    print("\nTest Results:")
    print(f"  mAP@0.5: {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    # ========== Per-image evaluation ==========
    print("\n" + "=" * 60)
    print("Computing per-image metrics...")
    print("=" * 60)
    
    # Get the actual output directory from training results
    # Ultralytics saves to runs/detect/{project}/{name}
    output_dir = Path(results.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Evaluate on test set per image
    per_image_df = evaluate_per_image(
        model, data_yaml, split='test', 
        imgsz=args.imgsz, conf_thresh=0.25, iou_thresh=0.5
    )
    
    # Save per-image results
    per_image_csv = output_dir / 'per_image_results.csv'
    per_image_df.to_csv(per_image_csv, index=False)
    print(f"Per-image results saved to: {per_image_csv}")
    
    # Sort by performance and save best/worst
    sorted_by_ap = per_image_df.sort_values('ap', ascending=False)
    
    # Save best and worst performing images
    n_samples = min(50, len(sorted_by_ap))
    best_images = sorted_by_ap.head(n_samples)
    worst_images = sorted_by_ap.tail(n_samples)
    
    best_csv = output_dir / 'best_images.csv'
    worst_csv = output_dir / 'worst_images.csv'
    best_images.to_csv(best_csv, index=False)
    worst_images.to_csv(worst_csv, index=False)
    
    print(f"Best {n_samples} images saved to: {best_csv}")
    print(f"Worst {n_samples} images saved to: {worst_csv}")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Per-Image Statistics:")
    print("=" * 60)
    print(f"Total images: {len(per_image_df)}")
    print(f"Mean AP@0.5: {per_image_df['ap'].mean():.4f}")
    print(f"Median AP@0.5: {per_image_df['ap'].median():.4f}")
    print(f"Std AP@0.5: {per_image_df['ap'].std():.4f}")
    print(f"Min AP@0.5: {per_image_df['ap'].min():.4f}")
    print(f"Max AP@0.5: {per_image_df['ap'].max():.4f}")
    
    # Images with 0 AP (complete failures)
    zero_ap = (per_image_df['ap'] == 0).sum()
    perfect_ap = (per_image_df['ap'] == 1.0).sum()
    print(f"\nImages with AP=0 (complete failures): {zero_ap} ({100*zero_ap/len(per_image_df):.1f}%)")
    print(f"Images with AP=1 (perfect detection): {perfect_ap} ({100*perfect_ap/len(per_image_df):.1f}%)")
    
    # Save summary statistics
    summary = {
        'model': args.model,
        'dataset': args.dataset,
        'timestamp': datetime.now().isoformat(),
        'total_images': len(per_image_df),
        'overall_metrics': {
            'mAP50': float(metrics.box.map50),
            'mAP50_95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
        },
        'per_image_stats': {
            'mean_ap': float(per_image_df['ap'].mean()),
            'median_ap': float(per_image_df['ap'].median()),
            'std_ap': float(per_image_df['ap'].std()),
            'min_ap': float(per_image_df['ap'].min()),
            'max_ap': float(per_image_df['ap'].max()),
            'zero_ap_count': int(zero_ap),
            'perfect_ap_count': int(perfect_ap),
            'mean_precision': float(per_image_df['precision'].mean()),
            'mean_recall': float(per_image_df['recall'].mean()),
            'mean_f1': float(per_image_df['f1'].mean()),
        },
        'worst_5_images': worst_images.head(5)[['image_name', 'ap', 'precision', 'recall', 'num_gt', 'tp', 'fp', 'fn']].to_dict('records'),
        'best_5_images': best_images.head(5)[['image_name', 'ap', 'precision', 'recall', 'num_gt', 'tp', 'fp', 'fn']].to_dict('records'),
    }
    
    summary_json = output_dir / 'evaluation_summary.json'
    with open(summary_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nEvaluation summary saved to: {summary_json}")
    

    # ========== Full Evaluation with Stratified Metrics ==========
    # Note: Stratified evaluation using trained YOLOv8-S as reference will be done
    # separately after all models are trained. See scripts/evaluate_with_reference.py
    print("\n" + "=" * 60)
    print("Basic evaluation complete.")
    print("Note: Stratified evaluation (using trained YOLOv8-S as reference)")
    print("      will be performed after all baselines are trained.")
    print("      Run: python scripts/evaluate_with_reference.py --dataset " + args.dataset)
    print("=" * 60)

    print("\n" + "=" * 60)
    print("Training and full evaluation complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
