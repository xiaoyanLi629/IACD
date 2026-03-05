"""
Evaluator class for IACD model evaluation.
"""

import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
import json

from .metrics import (
    compute_map, 
    compute_fn_recovery, 
    compute_map_at_hard,
    compute_difficulty_stratified_metrics
)


class Evaluator:
    """
    Evaluator for IACD and baseline models.
    
    Computes:
    - mAP@0.5 (standard detection metric)
    - mAP@Hard (mAP on hard samples)
    - FN Recovery Rate (recovery of reference model's false negatives)
    - Difficulty-stratified metrics (mAP@Easy, mAP@Medium, mAP@Hard)
    """
    
    def __init__(self, reference_model=None, device='cuda', 
                 easy_thresh=0.7, hard_thresh=0.3, conf_thresh=0.25,
                 iou_thresh=0.5, num_classes=1):
        """
        Args:
            reference_model: Reference model for difficulty stratification (e.g., YOLOv8)
            device: Evaluation device
            easy_thresh: Threshold for easy samples
            hard_thresh: Threshold for hard samples
            conf_thresh: Confidence threshold for predictions
        """
        self.reference_model = reference_model
        self.device = device
        self.easy_thresh = easy_thresh
        self.hard_thresh = hard_thresh
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.num_classes = num_classes
        
        self.reference_predictions = None
        
        # For incremental evaluation
        self.predictions = []
        self.targets = []
    
    def reset(self):
        """Reset the evaluator state."""
        self.predictions = []
        self.targets = []
    
    def update(self, pred_boxes, pred_conf, pred_labels, gt_boxes, gt_labels):
        """
        Update evaluator with predictions and targets for one image.
        
        Args:
            pred_boxes: Predicted boxes (N, 4)
            pred_conf: Predicted confidence scores (N,)
            pred_labels: Predicted class labels (N,)
            gt_boxes: Ground truth boxes (M, 4)
            gt_labels: Ground truth class labels (M,)
        """
        # Filter by confidence
        if len(pred_conf) > 0:
            mask = pred_conf > self.conf_thresh
            pred_boxes = pred_boxes[mask]
            pred_conf = pred_conf[mask]
            pred_labels = pred_labels[mask]
        
        self.predictions.append({
            'boxes': pred_boxes,
            'conf': pred_conf,
            'labels': pred_labels,
        })
        self.targets.append({
            'boxes': gt_boxes,
            'labels': gt_labels,
        })
    
    def compute(self):
        """
        Compute all metrics from accumulated predictions and targets.
        
        Returns:
            metrics: Dict with all evaluation metrics
        """
        if len(self.predictions) == 0:
            return {'mAP@0.5': 0.0, 'precision': 0.0, 'recall': 0.0}
        
        # Compute TP, FP, FN
        tp, fp, fn = self._compute_tp_fp_fn(self.predictions, self.targets, self.iou_thresh)
        
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        
        # Simplified mAP (proper implementation uses AP per class)
        mAP = precision * recall  # Approximation
        
        return {
            'mAP@0.5': mAP,
            'precision': precision,
            'recall': recall,
            'TP': tp,
            'FP': fp,
            'FN': fn,
        }
    
    def evaluate(self, model, dataloader, num_classes=1):
        """
        Evaluate model on dataset.
        
        Args:
            model: Model to evaluate
            dataloader: Data loader
            num_classes: Number of classes
        
        Returns:
            metrics: Dict with all evaluation metrics
        """
        model.eval()
        model.to(self.device)
        
        # Collect predictions and targets
        all_predictions = []
        all_targets = []
        
        print("Running inference...")
        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Evaluating'):
                images = batch['images'].to(self.device)
                
                # Get predictions
                output = model(images)
                
                # Process each image in batch
                for i in range(len(output['boxes'])):
                    pred_boxes = output['boxes'][i]
                    pred_conf = output['conf'][i]
                    pred_labels = output['cls'][i]
                    
                    # Filter by confidence
                    mask = pred_conf > self.conf_thresh
                    
                    all_predictions.append({
                        'boxes': pred_boxes[mask].cpu(),
                        'conf': pred_conf[mask].cpu(),
                        'labels': pred_labels[mask].cpu(),
                    })
                    
                    # Get ground truth
                    n = batch['num_boxes'][i].item()
                    all_targets.append({
                        'boxes': batch['bboxes'][i, :n].cpu(),
                        'labels': batch['labels'][i, :n].cpu(),
                    })
        
        # Get reference predictions if reference model is available
        if self.reference_model is not None and self.reference_predictions is None:
            print("Running reference model inference...")
            self.reference_predictions = self._get_reference_predictions(dataloader)
        
        # Compute metrics
        print("Computing metrics...")
        metrics = self._compute_all_metrics(
            all_predictions, all_targets, num_classes
        )
        
        return metrics
    
    def _get_reference_predictions(self, dataloader):
        """
        Get predictions from reference model.
        
        Args:
            dataloader: Data loader
        
        Returns:
            List of prediction dicts
        """
        self.reference_model.eval()
        self.reference_model.to(self.device)
        
        all_predictions = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Reference model'):
                images = batch['images'].to(self.device)
                
                # Get predictions
                output = self.reference_model(images)
                
                for i in range(len(output['boxes'])):
                    all_predictions.append({
                        'boxes': output['boxes'][i].cpu(),
                        'conf': output['conf'][i].cpu(),
                        'labels': output['cls'][i].cpu() if 'cls' in output else torch.zeros(len(output['boxes'][i])),
                    })
        
        return all_predictions
    
    def _compute_all_metrics(self, predictions, targets, num_classes):
        """
        Compute all evaluation metrics.
        
        Args:
            predictions: List of prediction dicts
            targets: List of target dicts
            num_classes: Number of classes
        
        Returns:
            metrics: Dict with all metrics
        """
        metrics = {}
        
        # Standard mAP@0.5
        mAP, ap_per_class, _ = compute_map(
            predictions, targets, [0.5], num_classes
        )
        metrics['mAP@0.5'] = mAP
        metrics['AP_per_class'] = ap_per_class
        
        # mAP@0.5:0.95 (COCO style)
        mAP_coco, _, _ = compute_map(
            predictions, targets, 
            np.arange(0.5, 1.0, 0.05).tolist(), 
            num_classes
        )
        metrics['mAP@0.5:0.95'] = mAP_coco
        
        # Metrics requiring reference model
        if self.reference_predictions is not None:
            # FN Recovery Rate
            fn_recovery, num_fn, num_recovered = compute_fn_recovery(
                predictions, targets, self.reference_predictions,
                self.conf_thresh, 0.5
            )
            metrics['FN_Recovery'] = fn_recovery
            metrics['num_FN'] = num_fn
            metrics['num_recovered'] = num_recovered
            
            # mAP@Hard
            mAP_hard, num_hard = compute_map_at_hard(
                predictions, targets, self.reference_predictions,
                self.hard_thresh, 0.5, num_classes
            )
            metrics['mAP@Hard'] = mAP_hard
            metrics['num_hard_samples'] = num_hard
            
            # Difficulty-stratified metrics
            stratified = compute_difficulty_stratified_metrics(
                predictions, targets, self.reference_predictions,
                self.easy_thresh, self.hard_thresh, 0.5, num_classes
            )
            metrics.update(stratified)
        
        # Compute recall and precision
        tp, fp, fn = self._compute_tp_fp_fn(predictions, targets)
        metrics['Precision'] = tp / (tp + fp + 1e-7)
        metrics['Recall'] = tp / (tp + fn + 1e-7)
        metrics['F1'] = 2 * metrics['Precision'] * metrics['Recall'] / (metrics['Precision'] + metrics['Recall'] + 1e-7)
        
        return metrics
    
    def _compute_tp_fp_fn(self, predictions, targets, iou_thresh=0.5):
        """
        Compute true positives, false positives, and false negatives.
        """
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for pred, gt in zip(predictions, targets):
            pred_boxes = pred['boxes']
            gt_boxes = gt['boxes']
            
            if len(gt_boxes) == 0:
                total_fp += len(pred_boxes)
                continue
            
            if len(pred_boxes) == 0:
                total_fn += len(gt_boxes)
                continue
            
            from torchvision.ops import box_iou
            ious = box_iou(pred_boxes, gt_boxes)
            
            matched_gt = set()
            for i in range(len(pred_boxes)):
                max_iou, max_idx = ious[i].max(dim=0)
                if max_iou >= iou_thresh and max_idx.item() not in matched_gt:
                    total_tp += 1
                    matched_gt.add(max_idx.item())
                else:
                    total_fp += 1
            
            total_fn += len(gt_boxes) - len(matched_gt)
        
        return total_tp, total_fp, total_fn
    
    def evaluate_with_visualization(self, model, dataloader, save_dir, 
                                    num_samples=50, num_classes=1):
        """
        Evaluate and save visualizations.
        
        Args:
            model: Model to evaluate
            dataloader: Data loader
            save_dir: Directory to save visualizations
            num_samples: Number of samples to visualize
            num_classes: Number of classes
        
        Returns:
            metrics: Dict with metrics
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Run evaluation
        metrics = self.evaluate(model, dataloader, num_classes)
        
        # Save metrics
        with open(save_dir / 'metrics.json', 'w') as f:
            json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v 
                      for k, v in metrics.items()}, f, indent=2)
        
        # Generate visualizations
        self._save_visualizations(model, dataloader, save_dir, num_samples)
        
        return metrics
    
    def _save_visualizations(self, model, dataloader, save_dir, num_samples):
        """
        Save detection visualizations.
        """
        import cv2
        import matplotlib.pyplot as plt
        
        model.eval()
        model.to(self.device)
        
        samples_saved = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if samples_saved >= num_samples:
                    break
                
                images = batch['images'].to(self.device)
                output = model(images)
                
                for i in range(len(images)):
                    if samples_saved >= num_samples:
                        break
                    
                    # Get image
                    img = images[i].cpu().permute(1, 2, 0).numpy()
                    img = (img * 255).astype(np.uint8)
                    
                    # Get predictions
                    boxes = output['boxes'][i].cpu().numpy()
                    conf = output['conf'][i].cpu().numpy()
                    types = output['types'][i].cpu().numpy() if 'types' in output else np.zeros(len(boxes))
                    
                    # Get ground truth
                    n = batch['num_boxes'][i].item()
                    gt_boxes = batch['bboxes'][i, :n].cpu().numpy()
                    
                    # Create visualization
                    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
                    
                    # Original with GT
                    axes[0].imshow(img)
                    for box in gt_boxes:
                        rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                            fill=False, color='green', linewidth=2)
                        axes[0].add_patch(rect)
                    axes[0].set_title('Ground Truth')
                    axes[0].axis('off')
                    
                    # Predictions
                    axes[1].imshow(img)
                    colors = {0: 'blue', 1: 'orange', 2: 'red'}  # detected, inferred, suspicious
                    for box, c, t in zip(boxes, conf, types):
                        if c > self.conf_thresh:
                            color = colors.get(int(t), 'blue')
                            rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                                fill=False, color=color, linewidth=2)
                            axes[1].add_patch(rect)
                            axes[1].text(box[0], box[1]-5, f'{c:.2f}', color=color, fontsize=8)
                    axes[1].set_title('Predictions (Blue: Detected, Orange: Inferred, Red: Suspicious)')
                    axes[1].axis('off')
                    
                    # Heatmaps (if available)
                    if 'blind_map' in output:
                        blind_map = output['blind_map'][i, 0].cpu().numpy()
                        axes[2].imshow(blind_map, cmap='hot')
                        axes[2].set_title('Blind Spot Map')
                        axes[2].axis('off')
                    else:
                        axes[2].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(save_dir / f'sample_{samples_saved:04d}.png', dpi=150)
                    plt.close()
                    
                    samples_saved += 1
        
        print(f"Saved {samples_saved} visualizations to {save_dir}")
    
    def set_reference_predictions(self, predictions):
        """
        Set pre-computed reference predictions.
        
        Args:
            predictions: List of prediction dicts
        """
        self.reference_predictions = predictions
    
    def save_reference_predictions(self, save_path):
        """
        Save reference predictions to file.
        
        Args:
            save_path: Path to save file
        """
        if self.reference_predictions is None:
            raise ValueError("No reference predictions to save")
        
        torch.save(self.reference_predictions, save_path)
        print(f"Saved reference predictions to {save_path}")
    
    def load_reference_predictions(self, load_path):
        """
        Load reference predictions from file.
        
        Args:
            load_path: Path to load file
        """
        self.reference_predictions = torch.load(load_path)
        print(f"Loaded reference predictions from {load_path}")
