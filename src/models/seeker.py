"""
Seeker Branch for IACD model.
Detection branch that finds visible targets, guided by Hider's hints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .common import Conv, C2f


class AttentionModulator(nn.Module):
    """
    Modulates feature maps based on Hider's blind spot hint.
    
    Key insight: Increase attention in areas Hider thinks are blind spots.
    
    Input:
        features: (B, C, H, W) - feature map
        hint: (B, 1, H, W) - blind spot hint from Hider
    
    Output:
        modulated: (B, C, H, W) - attention-modulated features
    """
    
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        
        # Channel attention gate
        self.channel_gate = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        
        # Spatial attention gate
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(in_channels + 1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        
        # Learnable boost factor
        self.boost_factor = nn.Parameter(torch.ones(1))
    
    def forward(self, features, hint):
        """
        Args:
            features: (B, C, H, W) feature map
            hint: (B, 1, H, W) blind spot hint
        
        Returns:
            modulated: (B, C, H, W) attention-modulated features
        """
        # Ensure hint has same spatial size as features
        if hint.shape[-2:] != features.shape[-2:]:
            hint = F.interpolate(hint, size=features.shape[-2:], mode='bilinear', align_corners=False)
        
        # Concatenate features and hint
        combined = torch.cat([features, hint], dim=1)
        
        # Compute attention weights
        channel_weights = self.channel_gate(combined)  # (B, C, H, W)
        spatial_weights = self.spatial_gate(combined)  # (B, 1, H, W)
        
        # Boost attention in blind spots (where hint is high)
        # Formula: features * channel_weights * (1 + boost * spatial_weights * hint)
        attention = channel_weights * (1 + self.boost_factor * spatial_weights * hint)
        modulated = features * attention
        
        return modulated


class DetectionHead(nn.Module):
    """
    Detection head for a single feature level.
    Outputs bounding boxes and confidence scores.
    """
    
    def __init__(self, in_channels, num_classes, num_anchors=3, reg_max=16):
        """
        Args:
            in_channels: Input feature channels
            num_classes: Number of object classes
            num_anchors: Number of anchors per location
            reg_max: Maximum value for DFL regression
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.reg_max = reg_max
        
        # Shared convolutions
        self.stem = nn.Sequential(
            Conv(in_channels, in_channels, 3, 1),
            Conv(in_channels, in_channels, 3, 1),
        )
        
        # Classification head
        self.cls_conv = nn.Sequential(
            Conv(in_channels, in_channels, 3, 1),
            Conv(in_channels, in_channels, 3, 1),
        )
        self.cls_pred = nn.Conv2d(in_channels, num_classes * num_anchors, 1)
        
        # Regression head (box coordinates)
        self.reg_conv = nn.Sequential(
            Conv(in_channels, in_channels, 3, 1),
            Conv(in_channels, in_channels, 3, 1),
        )
        self.reg_pred = nn.Conv2d(in_channels, 4 * num_anchors, 1)  # x, y, w, h
        
        # Objectness head
        self.obj_pred = nn.Conv2d(in_channels, num_anchors, 1)
        
        self._init_bias()
    
    def _init_bias(self):
        """Initialize biases for better convergence."""
        # Initialize classification bias for class imbalance
        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_value)
        
        # Initialize objectness bias
        nn.init.constant_(self.obj_pred.bias, bias_value)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) feature map
        
        Returns:
            cls_logits: (B, num_anchors * num_classes, H, W)
            reg_pred: (B, num_anchors * 4, H, W)
            obj_logits: (B, num_anchors, H, W)
        """
        x = self.stem(x)
        
        # Classification
        cls_feat = self.cls_conv(x)
        cls_logits = self.cls_pred(cls_feat)
        
        # Regression
        reg_feat = self.reg_conv(x)
        reg_pred = self.reg_pred(reg_feat)
        
        # Objectness
        obj_logits = self.obj_pred(x)
        
        return cls_logits, reg_pred, obj_logits


class ConfidenceMapGenerator(nn.Module):
    """
    Generates detection confidence heatmap from detection outputs.
    Used to communicate Seeker's coverage to Hider.
    """
    
    def __init__(self, map_size=80, sigma=2.0):
        """
        Args:
            map_size: Output map size (H, W)
            sigma: Gaussian sigma for confidence spread
        """
        super().__init__()
        self.map_size = map_size
        self.sigma = sigma
    
    def forward(self, boxes, conf, image_size=640):
        """
        Generate confidence map from detections.
        
        Args:
            boxes: (B, N, 4) detection boxes [x1, y1, x2, y2]
            conf: (B, N) confidence scores
            image_size: Original image size
        
        Returns:
            det_map: (B, 1, map_size, map_size) detection confidence map
        """
        B = boxes.shape[0]
        device = boxes.device
        
        # Initialize empty confidence map
        det_map = torch.zeros(B, 1, self.map_size, self.map_size, device=device)
        
        # Scale factor from image to map
        scale = self.map_size / image_size
        
        for b in range(B):
            valid_mask = conf[b] > 0.01  # Filter very low confidence
            if valid_mask.sum() == 0:
                continue
            
            valid_boxes = boxes[b][valid_mask]
            valid_conf = conf[b][valid_mask]
            
            # Convert boxes to map coordinates
            cx = ((valid_boxes[:, 0] + valid_boxes[:, 2]) / 2 * scale).long().clamp(0, self.map_size - 1)
            cy = ((valid_boxes[:, 1] + valid_boxes[:, 3]) / 2 * scale).long().clamp(0, self.map_size - 1)
            
            # Add confidence to map (simple version: just add at center)
            for i in range(len(valid_conf)):
                det_map[b, 0, cy[i], cx[i]] = max(det_map[b, 0, cy[i], cx[i]], valid_conf[i])
        
        # Apply Gaussian blur to spread confidence
        det_map = self._gaussian_blur(det_map)
        
        return det_map
    
    def _gaussian_blur(self, x, kernel_size=5):
        """Apply Gaussian blur to confidence map."""
        # Create Gaussian kernel
        sigma = self.sigma
        coords = torch.arange(kernel_size, device=x.device).float() - kernel_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        
        # Separable convolution
        kernel_h = g.view(1, 1, 1, -1)
        kernel_v = g.view(1, 1, -1, 1)
        
        x = F.conv2d(x, kernel_h, padding=(0, kernel_size // 2))
        x = F.conv2d(x, kernel_v, padding=(kernel_size // 2, 0))
        
        return x


class SeekerBranch(nn.Module):
    """
    Detection branch - finds visible targets.
    
    Input:
        F_shared: {P3, P4, P5} from backbone
        blind_hint: (B, 1, 80, 80) from Hider (optional, for rounds > 1)
    
    Output:
        boxes: (B, N, 4) - detection boxes [x1, y1, x2, y2]
        conf: (B, N) - confidence scores
        cls: (B, N) - class predictions
        det_map: (B, 1, 80, 80) - detection confidence heatmap
        raw_outputs: dict with raw predictions for loss computation
    """
    
    def __init__(self, num_classes=1, num_anchors=3, 
                 anchor_scales=[32, 64, 128], 
                 anchor_ratios=[0.5, 1.0, 2.0],
                 conf_thresh=0.25,
                 nms_thresh=0.45,
                 use_attention_mod=True,
                 **kwargs):
        """
        Args:
            num_classes: Number of detection classes
            num_anchors: Number of anchors per location
            anchor_scales: Anchor scales for P3, P4, P5
            anchor_ratios: Anchor aspect ratios
            conf_thresh: Confidence threshold for detection
            nms_thresh: NMS IoU threshold
            use_attention_mod: Whether to use attention modulation (for ablation)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.use_attention_mod = use_attention_mod
        
        # Generate anchors for each scale
        self.register_buffer('anchors_p3', self._generate_anchors(anchor_scales[0], anchor_ratios))
        self.register_buffer('anchors_p4', self._generate_anchors(anchor_scales[1], anchor_ratios))
        self.register_buffer('anchors_p5', self._generate_anchors(anchor_scales[2], anchor_ratios))
        
        # Attention modulator (uses Hider's hint) - optional for ablation
        if use_attention_mod:
            self.attention_mod_p3 = AttentionModulator(256)
            self.attention_mod_p4 = AttentionModulator(256)
            self.attention_mod_p5 = AttentionModulator(256)
        else:
            self.attention_mod_p3 = None
            self.attention_mod_p4 = None
            self.attention_mod_p5 = None
        
        # Detection heads for each scale
        self.detect_p3 = DetectionHead(256, num_classes, num_anchors)
        self.detect_p4 = DetectionHead(256, num_classes, num_anchors)
        self.detect_p5 = DetectionHead(256, num_classes, num_anchors)
        
        # Confidence map generator
        self.conf_map_gen = ConfidenceMapGenerator(map_size=80)
    
    def _generate_anchors(self, base_scale, ratios):
        """Generate anchors for a single scale."""
        anchors = []
        for r in ratios:
            w = base_scale * np.sqrt(r)
            h = base_scale / np.sqrt(r)
            anchors.append([w, h])
        return torch.tensor(anchors, dtype=torch.float32)
    
    def forward(self, F_shared, blind_hint=None):
        """
        Args:
            F_shared: dict with P3, P4, P5 feature maps
            blind_hint: (B, 1, 80, 80) blind spot hint from Hider
        
        Returns:
            dict with boxes, conf, cls, det_map, raw_outputs
        """
        P3, P4, P5 = F_shared['P3'], F_shared['P4'], F_shared['P5']
        
        # Apply attention modulation if hint is provided and attention mod is enabled
        if blind_hint is not None and self.use_attention_mod:
            P3 = self.attention_mod_p3(P3, blind_hint)
            P4 = self.attention_mod_p4(P4, blind_hint)
            P5 = self.attention_mod_p5(P5, blind_hint)
        
        # Detect at each scale
        cls_p3, reg_p3, obj_p3 = self.detect_p3(P3)
        cls_p4, reg_p4, obj_p4 = self.detect_p4(P4)
        cls_p5, reg_p5, obj_p5 = self.detect_p5(P5)
        
        # Store raw outputs for loss computation
        raw_outputs = {
            'P3': {'cls': cls_p3, 'reg': reg_p3, 'obj': obj_p3},
            'P4': {'cls': cls_p4, 'reg': reg_p4, 'obj': obj_p4},
            'P5': {'cls': cls_p5, 'reg': reg_p5, 'obj': obj_p5},
        }
        
        # Decode predictions
        boxes_p3, conf_p3, cls_pred_p3 = self._decode_predictions(
            cls_p3, reg_p3, obj_p3, self.anchors_p3, stride=8
        )
        boxes_p4, conf_p4, cls_pred_p4 = self._decode_predictions(
            cls_p4, reg_p4, obj_p4, self.anchors_p4, stride=16
        )
        boxes_p5, conf_p5, cls_pred_p5 = self._decode_predictions(
            cls_p5, reg_p5, obj_p5, self.anchors_p5, stride=32
        )
        
        # Merge detections from all scales
        boxes = torch.cat([boxes_p3, boxes_p4, boxes_p5], dim=1)
        conf = torch.cat([conf_p3, conf_p4, conf_p5], dim=1)
        cls_pred = torch.cat([cls_pred_p3, cls_pred_p4, cls_pred_p5], dim=1)
        
        # Apply NMS
        boxes, conf, cls_pred = self._batched_nms(boxes, conf, cls_pred)
        
        # Generate detection confidence map
        det_map = self.conf_map_gen(boxes, conf)
        
        return {
            'boxes': boxes,           # (B, N, 4)
            'conf': conf,             # (B, N)
            'cls': cls_pred,          # (B, N)
            'det_map': det_map,       # (B, 1, 80, 80)
            'raw_outputs': raw_outputs
        }
    
    def _decode_predictions(self, cls_logits, reg_pred, obj_logits, anchors, stride):
        """
        Decode raw predictions to boxes and confidences.
        
        Args:
            cls_logits: (B, num_anchors * num_classes, H, W)
            reg_pred: (B, num_anchors * 4, H, W)
            obj_logits: (B, num_anchors, H, W)
            anchors: (num_anchors, 2) anchor sizes [w, h]
            stride: Feature map stride
        
        Returns:
            boxes: (B, H*W*num_anchors, 4)
            conf: (B, H*W*num_anchors)
            cls_pred: (B, H*W*num_anchors)
        """
        B, _, H, W = cls_logits.shape
        device = cls_logits.device
        
        # Create grid
        yv, xv = torch.meshgrid(torch.arange(H, device=device), 
                                torch.arange(W, device=device), indexing='ij')
        grid = torch.stack([xv, yv], dim=-1).float()  # (H, W, 2)
        
        # Reshape predictions
        cls_logits = cls_logits.view(B, self.num_anchors, self.num_classes, H, W)
        cls_logits = cls_logits.permute(0, 1, 3, 4, 2).reshape(B, -1, self.num_classes)
        
        reg_pred = reg_pred.view(B, self.num_anchors, 4, H, W)
        reg_pred = reg_pred.permute(0, 1, 3, 4, 2).reshape(B, -1, 4)
        
        obj_logits = obj_logits.view(B, self.num_anchors, H, W)
        obj_logits = obj_logits.permute(0, 2, 3, 1).reshape(B, -1)
        
        # Decode boxes
        # reg_pred: [dx, dy, dw, dh] -> [x1, y1, x2, y2]
        anchors = anchors.to(device)
        anchor_grid = anchors.view(1, self.num_anchors, 1, 1, 2).expand(1, -1, H, W, -1)
        anchor_grid = anchor_grid.reshape(1, -1, 2)
        
        grid_expanded = grid.view(1, 1, H, W, 2).expand(1, self.num_anchors, -1, -1, -1)
        grid_expanded = grid_expanded.reshape(1, -1, 2)
        
        # Center coordinates
        cx = (grid_expanded[..., 0] + torch.sigmoid(reg_pred[..., 0])) * stride
        cy = (grid_expanded[..., 1] + torch.sigmoid(reg_pred[..., 1])) * stride
        
        # Width and height
        w = anchor_grid[..., 0] * torch.exp(reg_pred[..., 2].clamp(-5, 5))
        h = anchor_grid[..., 1] * torch.exp(reg_pred[..., 3].clamp(-5, 5))
        
        # Convert to x1, y1, x2, y2
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        
        boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        
        # Compute confidence (objectness * class probability)
        obj_conf = torch.sigmoid(obj_logits)
        cls_conf = torch.sigmoid(cls_logits)
        
        if self.num_classes == 1:
            conf = obj_conf * cls_conf.squeeze(-1)
            cls_pred = torch.zeros_like(conf, dtype=torch.long)
        else:
            cls_conf_max, cls_pred = cls_conf.max(dim=-1)
            conf = obj_conf * cls_conf_max
        
        return boxes, conf, cls_pred
    
    def _batched_nms(self, boxes, conf, cls_pred, max_det=300):
        """
        Apply NMS to batched predictions.
        
        Args:
            boxes: (B, N, 4)
            conf: (B, N)
            cls_pred: (B, N)
            max_det: Maximum detections to keep
        
        Returns:
            Filtered boxes, conf, cls_pred
        """
        B = boxes.shape[0]
        device = boxes.device
        
        # Pad outputs to fixed size
        out_boxes = torch.zeros(B, max_det, 4, device=device)
        out_conf = torch.zeros(B, max_det, device=device)
        out_cls = torch.zeros(B, max_det, dtype=torch.long, device=device)
        
        for b in range(B):
            # Filter by confidence threshold
            mask = conf[b] > self.conf_thresh
            if mask.sum() == 0:
                continue
            
            b_boxes = boxes[b][mask]
            b_conf = conf[b][mask]
            b_cls = cls_pred[b][mask]
            
            # Apply NMS
            from torchvision.ops import batched_nms
            keep = batched_nms(b_boxes, b_conf, b_cls, self.nms_thresh)
            keep = keep[:max_det]
            
            n_keep = len(keep)
            out_boxes[b, :n_keep] = b_boxes[keep]
            out_conf[b, :n_keep] = b_conf[keep]
            out_cls[b, :n_keep] = b_cls[keep]
        
        return out_boxes, out_conf, out_cls
