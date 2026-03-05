"""
Negotiator module for IACD model.
Fuses Seeker and Hider outputs into final detection results.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou


class Negotiator(nn.Module):
    """
    Fuses Seeker and Hider outputs into final detection.
    
    Three output types:
    1. Detected: High-confidence Seeker detection (type=0)
    2. Inferred: Low-confidence Seeker + High blind spot → boosted (type=1)
    3. Suspicious: Hider proposal not covered by Seeker (type=2)
    
    Input:
        seeker_outputs: list of Seeker outputs from each round
        hider_outputs: list of Hider outputs from each round
        round_weights: learnable weights for each round
    
    Output:
        boxes: list of (N_i, 4) per image
        conf: list of (N_i,) per image
        cls: list of (N_i,) per image
        types: list of (N_i,) per image [0=detected, 1=inferred, 2=suspicious]
        suit_map: (B, 1, 80, 80)
        blind_map: (B, 1, 80, 80)
    """
    
    def __init__(self, high_conf=0.5, low_conf=0.2, blind_thresh=0.5, 
                 iou_thresh=0.5, max_det=300):
        """
        Args:
            high_conf: Threshold for high-confidence detections
            low_conf: Threshold for low-confidence detections (for boosting)
            blind_thresh: Threshold for blind spot score
            iou_thresh: IoU threshold for matching proposals to detections
            max_det: Maximum detections per image
        """
        super().__init__()
        
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.blind_thresh = blind_thresh
        self.iou_thresh = iou_thresh
        self.max_det = max_det
        
        # Confidence boosting network
        # Input: [seeker_conf, blind_score, suit_score]
        self.boost_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Proposal scoring network
        # Input: [prop_conf, blind_score, suit_score]
        self.prop_score_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    
    def forward(self, seeker_outputs, hider_outputs, round_weights=None):
        """
        Fuse Seeker and Hider outputs.
        
        Args:
            seeker_outputs: list of dicts from Seeker (one per round)
            hider_outputs: list of dicts from Hider (one per round)
            round_weights: (num_rounds,) learnable weights
        
        Returns:
            dict with final detection results
        """
        # Use final round outputs
        final_seeker = seeker_outputs[-1]
        final_hider = hider_outputs[-1]
        
        boxes = final_seeker['boxes']        # (B, N, 4)
        conf = final_seeker['conf']          # (B, N)
        cls_pred = final_seeker['cls']       # (B, N)
        
        blind_map = final_hider['blind_map']  # (B, 1, 80, 80)
        suit_map = final_hider['suit_map']    # (B, 1, 80, 80)
        proposals = final_hider['proposals']  # (B, K, 4)
        prop_conf = final_hider['prop_conf']  # (B, K)
        
        B = boxes.shape[0]
        device = boxes.device
        
        # Process each image in batch
        final_boxes = []
        final_conf = []
        final_cls = []
        final_types = []
        
        for b in range(B):
            b_boxes, b_conf, b_cls, b_types = self._process_single(
                boxes[b], conf[b], cls_pred[b],
                blind_map[b], suit_map[b],
                proposals[b], prop_conf[b]
            )
            final_boxes.append(b_boxes)
            final_conf.append(b_conf)
            final_cls.append(b_cls)
            final_types.append(b_types)
        
        return {
            'boxes': final_boxes,       # list of (N_i, 4)
            'conf': final_conf,         # list of (N_i,)
            'cls': final_cls,           # list of (N_i,)
            'types': final_types,       # list of (N_i,)
            'suit_map': suit_map,       # (B, 1, 80, 80)
            'blind_map': blind_map,     # (B, 1, 80, 80)
        }
    
    def _process_single(self, boxes, conf, cls_pred, blind_map, suit_map, proposals, prop_conf):
        """
        Process single image.
        
        Args:
            boxes: (N, 4) detection boxes
            conf: (N,) confidence scores
            cls_pred: (N,) class predictions
            blind_map: (1, 80, 80) blind spot map
            suit_map: (1, 80, 80) suitability map
            proposals: (K, 4) proposal boxes
            prop_conf: (K,) proposal confidence
        
        Returns:
            boxes, conf, cls, types for this image
        """
        device = boxes.device
        
        all_boxes = []
        all_conf = []
        all_cls = []
        all_types = []
        
        # 1. High-confidence detections (Type 0: Detected)
        high_mask = conf > self.high_conf
        if high_mask.sum() > 0:
            all_boxes.append(boxes[high_mask])
            all_conf.append(conf[high_mask])
            all_cls.append(cls_pred[high_mask])
            all_types.append(torch.zeros(high_mask.sum(), dtype=torch.long, device=device))
        
        # 2. Low-confidence detections that might be boosted (Type 1: Inferred)
        low_mask = (conf > self.low_conf) & (conf <= self.high_conf)
        if low_mask.sum() > 0:
            low_boxes = boxes[low_mask]
            low_conf = conf[low_mask]
            low_cls = cls_pred[low_mask]
            
            # Get blind and suit scores for these boxes
            blind_scores = self._sample_map_at_boxes(blind_map, low_boxes)
            suit_scores = self._sample_map_at_boxes(suit_map, low_boxes)
            
            # Boost confidence based on blind spot evidence
            boost_mask = blind_scores > self.blind_thresh
            if boost_mask.sum() > 0:
                boost_boxes = low_boxes[boost_mask]
                boost_low_conf = low_conf[boost_mask]
                boost_blind = blind_scores[boost_mask]
                boost_suit = suit_scores[boost_mask]
                
                # Compute boosted confidence
                boost_input = torch.stack([boost_low_conf, boost_blind, boost_suit], dim=1)
                boost_factor = self.boost_net(boost_input).squeeze(-1)
                boosted_conf = boost_low_conf + (1 - boost_low_conf) * boost_factor * 0.5
                
                all_boxes.append(boost_boxes)
                all_conf.append(boosted_conf)
                all_cls.append(low_cls[boost_mask])
                all_types.append(torch.ones(boost_mask.sum(), dtype=torch.long, device=device))
        
        # 3. Hider proposals not covered by Seeker (Type 2: Suspicious)
        if prop_conf.max() > 0.1:  # Only if there are meaningful proposals
            # Find proposals that don't overlap with existing detections
            existing_boxes = boxes[conf > self.low_conf] if (conf > self.low_conf).sum() > 0 else None
            
            if existing_boxes is not None and len(existing_boxes) > 0:
                # Compute IoU between proposals and existing detections
                ious = box_iou(proposals, existing_boxes)
                max_iou, _ = ious.max(dim=1)
                novel_mask = max_iou < self.iou_thresh
            else:
                novel_mask = torch.ones(proposals.shape[0], dtype=torch.bool, device=device)
            
            # Filter by proposal confidence
            conf_mask = prop_conf > 0.3
            suspicious_mask = novel_mask & conf_mask
            
            if suspicious_mask.sum() > 0:
                sus_boxes = proposals[suspicious_mask]
                sus_prop_conf = prop_conf[suspicious_mask]
                
                # Get blind and suit scores
                sus_blind = self._sample_map_at_boxes(blind_map, sus_boxes)
                sus_suit = self._sample_map_at_boxes(suit_map, sus_boxes)
                
                # Score suspicious detections
                sus_input = torch.stack([sus_prop_conf, sus_blind, sus_suit], dim=1)
                sus_conf = self.prop_score_net(sus_input).squeeze(-1) * 0.5  # Lower confidence
                
                all_boxes.append(sus_boxes)
                all_conf.append(sus_conf)
                all_cls.append(torch.zeros(suspicious_mask.sum(), dtype=torch.long, device=device))
                all_types.append(torch.full((suspicious_mask.sum(),), 2, dtype=torch.long, device=device))
        
        # Concatenate all detections
        if len(all_boxes) > 0:
            final_boxes = torch.cat(all_boxes, dim=0)
            final_conf = torch.cat(all_conf, dim=0)
            final_cls = torch.cat(all_cls, dim=0)
            final_types = torch.cat(all_types, dim=0)
            
            # Sort by confidence and keep top detections
            if len(final_conf) > self.max_det:
                _, top_idx = final_conf.topk(self.max_det)
                final_boxes = final_boxes[top_idx]
                final_conf = final_conf[top_idx]
                final_cls = final_cls[top_idx]
                final_types = final_types[top_idx]
        else:
            final_boxes = torch.zeros(0, 4, device=device)
            final_conf = torch.zeros(0, device=device)
            final_cls = torch.zeros(0, dtype=torch.long, device=device)
            final_types = torch.zeros(0, dtype=torch.long, device=device)
        
        return final_boxes, final_conf, final_cls, final_types
    
    def _sample_map_at_boxes(self, feature_map, boxes, image_size=640):
        """
        Sample feature map values at box center locations.
        
        Args:
            feature_map: (1, H, W) feature map
            boxes: (N, 4) boxes [x1, y1, x2, y2]
            image_size: Original image size
        
        Returns:
            scores: (N,) sampled values
        """
        if boxes.shape[0] == 0:
            return torch.zeros(0, device=boxes.device)
        
        H, W = feature_map.shape[-2:]
        
        # Compute box centers
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        
        # Convert to feature map coordinates
        fx = (cx / image_size * W).long().clamp(0, W - 1)
        fy = (cy / image_size * H).long().clamp(0, H - 1)
        
        # Sample values
        scores = feature_map[0, fy, fx]
        
        return scores


class IterativeInteraction(nn.Module):
    """
    Manages multi-round interaction between Seeker and Hider.
    
    Process:
    Round 1: Seeker detects → Hider analyzes (cold start)
    Round 2: Seeker (with hint) detects → Hider refines
    Round 3: Final detection
    """
    
    def __init__(self, seeker, hider, num_rounds=3):
        """
        Args:
            seeker: SeekerBranch instance
            hider: HiderBranch instance
            num_rounds: Number of interaction rounds
        """
        super().__init__()
        
        self.seeker = seeker
        self.hider = hider
        self.num_rounds = num_rounds
        
        # Learnable round weights (for potential weighted combination)
        self.round_weights = nn.Parameter(torch.ones(num_rounds) / num_rounds)
    
    def forward(self, F_shared):
        """
        Run iterative Seeker-Hider interaction.
        
        Args:
            F_shared: dict with P3, P4, P5 feature maps from backbone
        
        Returns:
            seeker_outputs: list of Seeker outputs (one per round)
            hider_outputs: list of Hider outputs (one per round)
            round_weights: learnable weights
        """
        seeker_outputs = []
        hider_outputs = []
        
        blind_hint = None
        det_map = None
        
        for round_idx in range(self.num_rounds):
            # Seeker: detect objects (guided by Hider's hint if available)
            seeker_out = self.seeker(F_shared, blind_hint=blind_hint)
            seeker_outputs.append(seeker_out)
            det_map = seeker_out['det_map']
            
            # Hider: analyze environment and predict blind spots
            hider_out = self.hider(F_shared, det_map=det_map if round_idx > 0 else None)
            hider_outputs.append(hider_out)
            blind_hint = hider_out['blind_map']
        
        return seeker_outputs, hider_outputs, self.round_weights
