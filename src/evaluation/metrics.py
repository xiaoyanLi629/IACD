"""
Evaluation metrics for IACD.
"""

import numpy as np
import torch
from torchvision.ops import box_iou
from collections import defaultdict


def compute_map(predictions, targets, iou_thresholds=[0.5], num_classes=1):
    """
    Compute mean Average Precision (mAP).
    
    Args:
        predictions: List of dicts with 'boxes', 'conf', 'labels'
        targets: List of dicts with 'boxes', 'labels'
        iou_thresholds: List of IoU thresholds
        num_classes: Number of classes
    
    Returns:
        mAP: Mean AP across all classes and thresholds
        ap_per_class: AP for each class
        ap_per_threshold: AP for each threshold
    """
    all_aps = []
    ap_per_class = defaultdict(list)
    ap_per_threshold = defaultdict(list)
    
    for iou_thresh in iou_thresholds:
        for cls_id in range(num_classes):
            ap = compute_ap_single_class(
                predictions, targets, cls_id, iou_thresh
            )
            all_aps.append(ap)
            ap_per_class[cls_id].append(ap)
            ap_per_threshold[iou_thresh].append(ap)
    
    mAP = np.mean(all_aps) if all_aps else 0.0
    
    # Average per class and threshold
    ap_per_class = {k: np.mean(v) for k, v in ap_per_class.items()}
    ap_per_threshold = {k: np.mean(v) for k, v in ap_per_threshold.items()}
    
    return mAP, ap_per_class, ap_per_threshold


def compute_ap_single_class(predictions, targets, cls_id, iou_thresh):
    """
    Compute AP for a single class at a single IoU threshold.
    
    Args:
        predictions: List of prediction dicts
        targets: List of target dicts
        cls_id: Class ID
        iou_thresh: IoU threshold
    
    Returns:
        AP value
    """
    # Collect all predictions and targets for this class
    all_pred_boxes = []
    all_pred_scores = []
    all_pred_image_ids = []
    
    all_gt_boxes = []
    all_gt_image_ids = []
    
    for img_id, (pred, gt) in enumerate(zip(predictions, targets)):
        # Predictions
        if len(pred['boxes']) > 0:
            pred_mask = pred['labels'] == cls_id
            if pred_mask.sum() > 0:
                all_pred_boxes.append(pred['boxes'][pred_mask])
                all_pred_scores.append(pred['conf'][pred_mask])
                all_pred_image_ids.extend([img_id] * pred_mask.sum().item())
        
        # Ground truth
        if len(gt['boxes']) > 0:
            gt_mask = gt['labels'] == cls_id
            if gt_mask.sum() > 0:
                all_gt_boxes.append(gt['boxes'][gt_mask])
                all_gt_image_ids.extend([img_id] * gt_mask.sum().item())
    
    if len(all_gt_boxes) == 0:
        return 0.0 if len(all_pred_boxes) > 0 else 1.0
    
    if len(all_pred_boxes) == 0:
        return 0.0
    
    # Concatenate
    all_pred_boxes = torch.cat(all_pred_boxes)
    all_pred_scores = torch.cat(all_pred_scores)
    all_gt_boxes = torch.cat(all_gt_boxes)
    
    # Sort predictions by score
    sorted_indices = torch.argsort(all_pred_scores, descending=True)
    all_pred_boxes = all_pred_boxes[sorted_indices]
    all_pred_scores = all_pred_scores[sorted_indices]
    all_pred_image_ids = [all_pred_image_ids[i] for i in sorted_indices.tolist()]
    
    # Track which GT boxes have been matched
    num_gt = len(all_gt_boxes)
    gt_matched = {img_id: set() for img_id in set(all_gt_image_ids + all_pred_image_ids)}
    
    # Build GT index per image
    gt_per_image = defaultdict(list)
    for i, img_id in enumerate(all_gt_image_ids):
        gt_per_image[img_id].append(i)
    
    # Compute precision-recall curve
    tp = []
    fp = []
    
    for i, (pred_box, pred_score, img_id) in enumerate(zip(all_pred_boxes, all_pred_scores, all_pred_image_ids)):
        # Get GT boxes for this image
        gt_indices = gt_per_image[img_id]
        
        if len(gt_indices) == 0:
            fp.append(1)
            tp.append(0)
            continue
        
        # Compute IoU with all GT boxes in this image
        gt_boxes_img = all_gt_boxes[gt_indices]
        ious = box_iou(pred_box.unsqueeze(0), gt_boxes_img)[0]
        
        # Find best matching GT
        best_iou, best_idx = ious.max(dim=0)
        best_gt_idx = gt_indices[best_idx.item()]
        
        if best_iou >= iou_thresh and best_gt_idx not in gt_matched[img_id]:
            tp.append(1)
            fp.append(0)
            gt_matched[img_id].add(best_gt_idx)
        else:
            tp.append(0)
            fp.append(1)
    
    # Compute cumulative TP and FP
    tp = np.cumsum(tp)
    fp = np.cumsum(fp)
    
    # Compute precision and recall
    precision = tp / (tp + fp + 1e-7)
    recall = tp / num_gt
    
    # Compute AP using 11-point interpolation
    ap = compute_ap_from_pr(precision, recall)
    
    return ap


def compute_ap_from_pr(precision, recall, method='interp'):
    """
    Compute AP from precision-recall curve.
    
    Args:
        precision: Precision values
        recall: Recall values
        method: 'interp' for 11-point interpolation, 'all' for all points
    
    Returns:
        AP value
    """
    if method == 'interp':
        # 11-point interpolation
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            p_interp = precision[recall >= t].max() if (recall >= t).any() else 0
            ap += p_interp / 11
    else:
        # All-point interpolation
        mrec = np.concatenate(([0.], recall, [1.]))
        mpre = np.concatenate(([0.], precision, [0.]))
        
        # Make precision monotonically decreasing
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        
        # Find recall changes
        i = np.where(mrec[1:] != mrec[:-1])[0]
        
        # Compute AP
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    
    return ap


def compute_fn_recovery(predictions, targets, reference_predictions, 
                        conf_thresh=0.3, iou_thresh=0.5):
    """
    Compute False Negative Recovery Rate.
    
    This measures how many of the reference model's false negatives
    are recovered by the evaluated model.
    
    Args:
        predictions: List of prediction dicts from evaluated model
        targets: List of target dicts
        reference_predictions: List of prediction dicts from reference model
        conf_thresh: Confidence threshold for reference model
        iou_thresh: IoU threshold for matching
    
    Returns:
        fn_recovery_rate: Percentage of recovered FN
        num_fn: Number of FN in reference
        num_recovered: Number of recovered FN
    """
    total_fn = 0
    total_recovered = 0
    
    for pred, ref_pred, gt in zip(predictions, reference_predictions, targets):
        # Find reference model's false negatives
        fn_boxes = find_false_negatives(
            ref_pred['boxes'], ref_pred['conf'], gt['boxes'],
            conf_thresh, iou_thresh
        )
        
        if len(fn_boxes) == 0:
            continue
        
        total_fn += len(fn_boxes)
        
        # Check how many FN are recovered by evaluated model
        if len(pred['boxes']) == 0:
            continue
        
        # Filter predictions by confidence
        pred_mask = pred['conf'] > conf_thresh
        pred_boxes = pred['boxes'][pred_mask]
        
        if len(pred_boxes) == 0:
            continue
        
        # Compute IoU between FN and predictions
        ious = box_iou(fn_boxes, pred_boxes)
        
        # Count recovered FN (at least one prediction matches)
        max_iou, _ = ious.max(dim=1)
        recovered = (max_iou >= iou_thresh).sum().item()
        total_recovered += recovered
    
    fn_recovery_rate = total_recovered / (total_fn + 1e-7)
    
    return fn_recovery_rate, total_fn, total_recovered


def find_false_negatives(pred_boxes, pred_conf, gt_boxes, conf_thresh, iou_thresh):
    """
    Find ground truth boxes that are not detected.
    
    Args:
        pred_boxes: (N, 4) predicted boxes
        pred_conf: (N,) confidence scores
        gt_boxes: (M, 4) ground truth boxes
        conf_thresh: Confidence threshold
        iou_thresh: IoU threshold
    
    Returns:
        fn_boxes: (K, 4) false negative boxes
    """
    if len(gt_boxes) == 0:
        return torch.zeros(0, 4)
    
    # Filter predictions by confidence
    if len(pred_boxes) > 0:
        pred_mask = pred_conf > conf_thresh
        pred_boxes = pred_boxes[pred_mask]
    
    if len(pred_boxes) == 0:
        return gt_boxes
    
    # Compute IoU
    ious = box_iou(gt_boxes, pred_boxes)
    
    # Find GT boxes not matched
    max_iou, _ = ious.max(dim=1)
    fn_mask = max_iou < iou_thresh
    
    return gt_boxes[fn_mask]


def compute_map_at_hard(predictions, targets, reference_predictions,
                        hard_thresh=0.3, iou_thresh=0.5, num_classes=1):
    """
    Compute mAP on hard samples (samples where reference model has low confidence).
    
    Args:
        predictions: List of prediction dicts from evaluated model
        targets: List of target dicts
        reference_predictions: List of prediction dicts from reference model
        hard_thresh: Threshold for defining hard samples
        iou_thresh: IoU threshold
        num_classes: Number of classes
    
    Returns:
        mAP_hard: mAP on hard samples
        num_hard_samples: Number of hard samples
    """
    # Identify hard samples (GT boxes where reference has low confidence)
    hard_predictions = []
    hard_targets = []
    
    for pred, ref_pred, gt in zip(predictions, reference_predictions, targets):
        if len(gt['boxes']) == 0:
            continue
        
        # Find GT boxes that are hard for reference model
        hard_mask = identify_hard_gt(
            ref_pred['boxes'], ref_pred['conf'], gt['boxes'],
            hard_thresh, iou_thresh
        )
        
        if hard_mask.sum() == 0:
            continue
        
        # Keep only hard GT
        hard_gt = {
            'boxes': gt['boxes'][hard_mask],
            'labels': gt['labels'][hard_mask]
        }
        
        hard_predictions.append(pred)
        hard_targets.append(hard_gt)
    
    if len(hard_predictions) == 0:
        return 0.0, 0
    
    # Compute mAP on hard samples
    mAP_hard, _, _ = compute_map(hard_predictions, hard_targets, [iou_thresh], num_classes)
    
    return mAP_hard, len(hard_predictions)


def identify_hard_gt(pred_boxes, pred_conf, gt_boxes, hard_thresh, iou_thresh):
    """
    Identify GT boxes that are hard for the reference model.
    
    A GT box is hard if the reference model's best matching prediction
    has confidence <= hard_thresh.
    
    Args:
        pred_boxes: (N, 4) predicted boxes
        pred_conf: (N,) confidence scores
        gt_boxes: (M, 4) ground truth boxes
        hard_thresh: Threshold for hard samples
        iou_thresh: IoU threshold for matching
    
    Returns:
        hard_mask: (M,) boolean mask for hard GT boxes
    """
    if len(gt_boxes) == 0:
        return torch.zeros(0, dtype=torch.bool)
    
    if len(pred_boxes) == 0:
        return torch.ones(len(gt_boxes), dtype=torch.bool)
    
    # Compute IoU
    ious = box_iou(gt_boxes, pred_boxes)
    
    # For each GT, find best matching prediction
    hard_mask = torch.zeros(len(gt_boxes), dtype=torch.bool)
    
    for i in range(len(gt_boxes)):
        # Find predictions that match this GT
        matching_mask = ious[i] >= iou_thresh
        
        if matching_mask.sum() == 0:
            # No matching prediction -> hard
            hard_mask[i] = True
        else:
            # Check confidence of best matching prediction
            matching_conf = pred_conf[matching_mask]
            best_conf = matching_conf.max()
            
            if best_conf <= hard_thresh:
                hard_mask[i] = True
    
    return hard_mask


def compute_difficulty_stratified_metrics(predictions, targets, reference_predictions,
                                          easy_thresh=0.7, hard_thresh=0.3,
                                          iou_thresh=0.5, num_classes=1):
    """
    Compute metrics stratified by difficulty level.
    
    Difficulty is determined by reference model's confidence:
    - Easy: ref_conf > easy_thresh
    - Medium: hard_thresh < ref_conf <= easy_thresh
    - Hard: ref_conf <= hard_thresh
    
    Args:
        predictions: List of prediction dicts
        targets: List of target dicts
        reference_predictions: List of reference prediction dicts
        easy_thresh: Threshold for easy samples
        hard_thresh: Threshold for hard samples
        iou_thresh: IoU threshold
        num_classes: Number of classes
    
    Returns:
        metrics: Dict with mAP_easy, mAP_medium, mAP_hard
    """
    easy_preds, easy_targets = [], []
    medium_preds, medium_targets = [], []
    hard_preds, hard_targets = [], []
    
    for pred, ref_pred, gt in zip(predictions, reference_predictions, targets):
        if len(gt['boxes']) == 0:
            continue
        
        # Classify each GT box by difficulty
        difficulties = classify_gt_difficulty(
            ref_pred['boxes'], ref_pred['conf'], gt['boxes'],
            easy_thresh, hard_thresh, iou_thresh
        )
        
        # Split GT by difficulty
        easy_mask = difficulties == 0
        medium_mask = difficulties == 1
        hard_mask = difficulties == 2
        
        if easy_mask.sum() > 0:
            easy_preds.append(pred)
            easy_targets.append({
                'boxes': gt['boxes'][easy_mask],
                'labels': gt['labels'][easy_mask]
            })
        
        if medium_mask.sum() > 0:
            medium_preds.append(pred)
            medium_targets.append({
                'boxes': gt['boxes'][medium_mask],
                'labels': gt['labels'][medium_mask]
            })
        
        if hard_mask.sum() > 0:
            hard_preds.append(pred)
            hard_targets.append({
                'boxes': gt['boxes'][hard_mask],
                'labels': gt['labels'][hard_mask]
            })
    
    # Compute mAP for each difficulty level
    mAP_easy = compute_map(easy_preds, easy_targets, [iou_thresh], num_classes)[0] if easy_preds else 0
    mAP_medium = compute_map(medium_preds, medium_targets, [iou_thresh], num_classes)[0] if medium_preds else 0
    mAP_hard = compute_map(hard_preds, hard_targets, [iou_thresh], num_classes)[0] if hard_preds else 0
    
    return {
        'mAP_easy': mAP_easy,
        'mAP_medium': mAP_medium,
        'mAP_hard': mAP_hard,
        'num_easy': len(easy_preds),
        'num_medium': len(medium_preds),
        'num_hard': len(hard_preds),
    }


def classify_gt_difficulty(pred_boxes, pred_conf, gt_boxes, 
                           easy_thresh, hard_thresh, iou_thresh):
    """
    Classify GT boxes by difficulty.
    
    Returns:
        difficulties: (M,) tensor with values 0 (easy), 1 (medium), 2 (hard)
    """
    if len(gt_boxes) == 0:
        return torch.zeros(0, dtype=torch.long)
    
    difficulties = torch.ones(len(gt_boxes), dtype=torch.long)  # Default: medium
    
    if len(pred_boxes) == 0:
        return torch.full((len(gt_boxes),), 2, dtype=torch.long)  # All hard
    
    # Compute IoU
    ious = box_iou(gt_boxes, pred_boxes)
    
    for i in range(len(gt_boxes)):
        matching_mask = ious[i] >= iou_thresh
        
        if matching_mask.sum() == 0:
            difficulties[i] = 2  # Hard (no match)
        else:
            best_conf = pred_conf[matching_mask].max()
            
            if best_conf > easy_thresh:
                difficulties[i] = 0  # Easy
            elif best_conf <= hard_thresh:
                difficulties[i] = 2  # Hard
            else:
                difficulties[i] = 1  # Medium
    
    return difficulties
