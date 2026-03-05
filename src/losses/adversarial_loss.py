"""
Adversarial loss for Seeker-Hider collaboration.
Ensures coverage constraint: det_map + blind_map ≈ 1 in target regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialLoss(nn.Module):
    """
    Adversarial loss for Seeker-Hider collaboration.
    
    Core idea: In regions where targets exist, the combined coverage
    of Seeker (det_map) and Hider (blind_map) should approach 1.
    
    L_adv = MSE(det_map + blind_map, 1) in target regions
    
    This creates a collaborative dynamic:
    - If Seeker covers a region (high det_map), Hider doesn't need to (low blind_map)
    - If Seeker misses a region (low det_map), Hider should cover it (high blind_map)
    """
    
    def __init__(self, target_coverage=1.0, background_coverage=0.3):
        """
        Args:
            target_coverage: Target coverage in GT regions (default: 1.0)
            background_coverage: Target coverage in background (default: 0.3)
        """
        super().__init__()
        
        self.target_coverage = target_coverage
        self.background_coverage = background_coverage
        
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(self, seeker_output, hider_output, targets):
        """
        Compute adversarial loss.
        
        Args:
            seeker_output: dict with 'det_map'
            hider_output: dict with 'blind_map'
            targets: dict with 'bboxes', 'num_boxes'
        
        Returns:
            loss_dict: dict with loss components
        """
        det_map = seeker_output['det_map']      # (B, 1, H, W)
        blind_map = hider_output['blind_map']   # (B, 1, H, W)
        
        gt_boxes = targets['bboxes']            # (B, M, 4)
        num_boxes = targets['num_boxes']        # (B,)
        
        B = det_map.shape[0]
        H, W = det_map.shape[-2:]
        device = det_map.device
        
        # Combined coverage
        combined = det_map + blind_map  # (B, 1, H, W)
        
        # Create target mask from GT boxes
        target_mask = self._create_target_mask(gt_boxes, num_boxes, H, W, device)
        
        # Target coverage map
        target_coverage_map = torch.where(
            target_mask > 0.5,
            torch.full_like(combined, self.target_coverage),
            torch.full_like(combined, self.background_coverage)
        )
        
        # MSE loss
        loss_map = self.mse(combined, target_coverage_map)
        
        # Weight by target mask (higher weight for target regions)
        weights = target_mask * 2.0 + (1 - target_mask) * 0.5
        weighted_loss = (loss_map * weights).mean()
        
        # Coverage statistics
        with torch.no_grad():
            target_coverage_actual = (combined * target_mask).sum() / (target_mask.sum() + 1e-7)
            background_coverage_actual = (combined * (1 - target_mask)).sum() / ((1 - target_mask).sum() + 1e-7)
        
        return {
            'loss': weighted_loss,
            'target_coverage': target_coverage_actual,
            'background_coverage': background_coverage_actual
        }
    
    def _create_target_mask(self, boxes, num_boxes, H, W, device):
        """
        Create binary mask from bounding boxes.
        
        Args:
            boxes: (B, M, 4) boxes in xyxy format
            num_boxes: (B,) number of valid boxes per image
            H, W: Mask size
            device: Target device
        
        Returns:
            mask: (B, 1, H, W) binary mask
        """
        B = boxes.shape[0]
        mask = torch.zeros(B, 1, H, W, device=device)
        
        # Assume boxes are in 640x640 image coordinates
        image_size = 640
        scale_h = H / image_size
        scale_w = W / image_size
        
        for b in range(B):
            n = num_boxes[b].item()
            if n == 0:
                continue
            
            for i in range(n):
                box = boxes[b, i]
                
                # Convert to mask coordinates
                x1 = int(box[0] * scale_w)
                y1 = int(box[1] * scale_h)
                x2 = int(box[2] * scale_w)
                y2 = int(box[3] * scale_h)
                
                # Clamp to valid range
                x1 = max(0, min(x1, W - 1))
                y1 = max(0, min(y1, H - 1))
                x2 = max(0, min(x2 + 1, W))
                y2 = max(0, min(y2 + 1, H))
                
                if x2 > x1 and y2 > y1:
                    mask[b, 0, y1:y2, x1:x2] = 1.0
        
        return mask
