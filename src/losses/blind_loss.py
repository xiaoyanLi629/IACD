"""
Blind spot loss for Hider branch.
Weak supervision using Seeker's false negatives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou


class BlindSpotLoss(nn.Module):
    """
    Blind spot loss for training Hider.
    
    Core idea: Hider's blind_map should be high in regions where Seeker fails
    (false negatives). This provides weak supervision without needing
    explicit "concealment" annotations.
    
    L_blind = BCE(blind_map, FN_regions)
    """
    
    def __init__(self, conf_thresh=0.3, soft_fn_thresh=0.7, iou_thresh=0.5,
                 regularization_weight=0.1):
        """
        Args:
            conf_thresh: Confidence threshold for determining FN
            soft_fn_thresh: Higher threshold for "soft" FN when FN is sparse
            iou_thresh: IoU threshold for matching predictions to GT
            regularization_weight: Weight for suitability map regularization
        """
        super().__init__()
        
        self.conf_thresh = conf_thresh
        self.soft_fn_thresh = soft_fn_thresh
        self.iou_thresh = iou_thresh
        self.regularization_weight = regularization_weight
        
        self.bce = nn.BCELoss(reduction='mean')
    
    def forward(self, hider_output, seeker_output, targets, training_stage='joint'):
        """
        Compute blind spot loss.
        
        Args:
            hider_output: dict with 'blind_map', 'suit_map'
            seeker_output: dict with 'boxes', 'conf'
            targets: dict with 'bboxes', 'num_boxes'
            training_stage: 'hider' or 'joint'
        
        Returns:
            loss_dict: dict with loss components
        """
        blind_map = hider_output['blind_map']  # (B, 1, H, W)
        suit_map = hider_output['suit_map']    # (B, 1, H, W)
        
        pred_boxes = seeker_output['boxes']    # (B, N, 4)
        pred_conf = seeker_output['conf']      # (B, N)
        
        gt_boxes = targets['bboxes']           # (B, M, 4)
        num_boxes = targets['num_boxes']       # (B,)
        
        B = blind_map.shape[0]
        H, W = blind_map.shape[-2:]
        device = blind_map.device
        
        total_blind_loss = torch.tensor(0.0, device=device)
        total_reg_loss = torch.tensor(0.0, device=device)
        valid_samples = 0
        
        for b in range(B):
            n_gt = num_boxes[b].item()
            if n_gt == 0:
                continue
            
            gt = gt_boxes[b, :n_gt]  # (n_gt, 4)
            pred = pred_boxes[b]     # (N, 4)
            conf = pred_conf[b]      # (N,)
            
            # Find false negatives
            fn_regions = self._find_false_negatives(
                pred, conf, gt, 
                conf_thresh=self.conf_thresh,
                iou_thresh=self.iou_thresh
            )
            
            # Handle sparse FN signal
            if len(fn_regions) == 0 and training_stage == 'joint':
                # Use higher threshold to create "soft" FN
                fn_regions = self._find_false_negatives(
                    pred, conf, gt,
                    conf_thresh=self.soft_fn_thresh,
                    iou_thresh=self.iou_thresh
                )
            
            if len(fn_regions) > 0:
                # Create target map from FN regions
                fn_target = self._create_region_map(fn_regions, H, W, device)
                
                # Blind map should be high in FN regions
                blind_loss = self._compute_region_loss(blind_map[b, 0], fn_target)
                total_blind_loss += blind_loss
                valid_samples += 1
        
        # Average over valid samples
        if valid_samples > 0:
            total_blind_loss = total_blind_loss / valid_samples
        
        # Regularization: prevent suit_map from being all ones
        total_reg_loss = suit_map.mean() * self.regularization_weight
        
        loss = total_blind_loss + total_reg_loss
        
        return {
            'loss': loss,
            'blind_loss': total_blind_loss,
            'reg_loss': total_reg_loss,
            'num_fn': valid_samples
        }
    
    def _find_false_negatives(self, pred_boxes, pred_conf, gt_boxes, 
                              conf_thresh, iou_thresh):
        """
        Find ground truth boxes that are not detected by Seeker.
        
        Args:
            pred_boxes: (N, 4) predicted boxes
            pred_conf: (N,) confidence scores
            gt_boxes: (M, 4) ground truth boxes
            conf_thresh: Confidence threshold
            iou_thresh: IoU threshold for matching
        
        Returns:
            fn_boxes: (K, 4) false negative boxes
        """
        # Filter predictions by confidence
        conf_mask = pred_conf > conf_thresh
        high_conf_pred = pred_boxes[conf_mask]
        
        if high_conf_pred.shape[0] == 0:
            # All GT are false negatives
            return gt_boxes
        
        # Compute IoU between GT and predictions
        ious = box_iou(gt_boxes, high_conf_pred)  # (M, N')
        
        # For each GT, check if any prediction matches
        max_iou, _ = ious.max(dim=1)  # (M,)
        
        # GT boxes not matched are false negatives
        fn_mask = max_iou < iou_thresh
        fn_boxes = gt_boxes[fn_mask]
        
        return fn_boxes
    
    def _create_region_map(self, boxes, H, W, device, sigma=2.0):
        """
        Create a target map with Gaussian blobs at box centers.
        
        Args:
            boxes: (K, 4) boxes in xyxy format
            H, W: Target map size
            device: Target device
            sigma: Gaussian sigma
        
        Returns:
            region_map: (H, W) target map
        """
        region_map = torch.zeros(H, W, device=device)
        
        # Assume boxes are in 640x640 image coordinates
        image_size = 640
        scale_h = H / image_size
        scale_w = W / image_size
        
        for box in boxes:
            # Get box center in map coordinates
            cx = ((box[0] + box[2]) / 2 * scale_w).long().clamp(0, W - 1)
            cy = ((box[1] + box[3]) / 2 * scale_h).long().clamp(0, H - 1)
            
            # Get box size in map coordinates
            bw = (box[2] - box[0]) * scale_w
            bh = (box[3] - box[1]) * scale_h
            
            # Create Gaussian blob
            y_range = torch.arange(H, device=device).float()
            x_range = torch.arange(W, device=device).float()
            yy, xx = torch.meshgrid(y_range, x_range, indexing='ij')
            
            # Adaptive sigma based on box size
            adaptive_sigma = max(sigma, (bw + bh) / 4)
            
            gaussian = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * adaptive_sigma ** 2))
            region_map = torch.max(region_map, gaussian)
        
        return region_map
    
    def _compute_region_loss(self, pred_map, target_map):
        """
        Compute loss between predicted and target maps.

        Args:
            pred_map: (H, W) predicted blind spot map
            target_map: (H, W) target map (FN regions)

        Returns:
            loss: scalar loss value
        """
        # Disable autocast for BCE computation
        with torch.amp.autocast('cuda', enabled=False):
            pred_map = pred_map.float()
            target_map = target_map.float()

            # Clamp BOTH prediction and target to valid [0, 1] range
            pred_map = torch.clamp(pred_map, min=1e-6, max=1.0 - 1e-6)
            target_map = torch.clamp(target_map, min=0.0, max=1.0)

            # Guard against NaN / Inf from earlier layers
            if not torch.isfinite(pred_map).all():
                return torch.tensor(0.0, device=pred_map.device)

            # Weighted BCE: higher weight for positive regions
            pos_ratio = (target_map > 0.5).float().mean().clamp(min=0.01, max=0.99)
            neg_ratio = 1.0 - pos_ratio

            weights = target_map * (1.0 / pos_ratio) + (1.0 - target_map) * (1.0 / neg_ratio)
            w_mean = weights.mean().clamp(min=1e-6)
            weights = weights / w_mean

            loss = F.binary_cross_entropy(pred_map, target_map, weight=weights)

            if not torch.isfinite(loss):
                return torch.tensor(0.0, device=pred_map.device)

        return loss


class SuitabilityLoss(nn.Module):
    """
    Loss for training suitability map prediction.
    Used during Hider pretraining on COD10K.
    """
    
    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        """
        Args:
            bce_weight: Weight for BCE loss
            dice_weight: Weight for Dice loss
        """
        super().__init__()
        
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        self.bce = nn.BCELoss(reduction='mean')
    
    def forward(self, pred_map, target_mask):
        """
        Compute suitability loss.
        
        Args:
            pred_map: (B, 1, H, W) predicted suitability map
            target_mask: (B, 1, H, W) ground truth mask (from COD10K)
        
        Returns:
            loss_dict: dict with loss components
        """
        # Ensure same size
        if pred_map.shape != target_mask.shape:
            target_mask = F.interpolate(target_mask, size=pred_map.shape[-2:], 
                                       mode='bilinear', align_corners=False)
        
        # Disable autocast for BCE computation
        with torch.amp.autocast('cuda', enabled=False):
            # Use float32 for BCE to avoid autocast issues
            pred_map = pred_map.float()
            target_mask = target_mask.float()
            
            # Clamp prediction to avoid numerical issues
            pred_map_clamped = torch.clamp(pred_map, min=1e-7, max=1-1e-7)
            
            # BCE loss
            bce_loss = self.bce(pred_map_clamped, target_mask)
        
        # Dice loss
        dice_loss = self._dice_loss(pred_map, target_mask)
        
        loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        
        return {
            'loss': loss,
            'bce_loss': bce_loss,
            'dice_loss': dice_loss
        }
    
    def _dice_loss(self, pred, target, smooth=1e-5):
        """
        Compute Dice loss.
        
        Args:
            pred: (B, 1, H, W) predictions
            target: (B, 1, H, W) targets
            smooth: Smoothing factor
        
        Returns:
            dice_loss: scalar
        """
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2 * intersection + smooth) / (union + smooth)
        
        return 1 - dice
