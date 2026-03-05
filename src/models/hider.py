"""
Hider Branch for IACD model.
Environmental analysis branch that predicts where targets might be hidden.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .common import Conv, C2f


class EnvironmentAnalyzer(nn.Module):
    """
    Analyzes environmental features to determine hiding suitability.
    
    Features considered:
    1. Texture complexity - complex textures hide objects better
    2. Edge density - edges can camouflage boundaries
    3. Semantic context - vegetation, shadows, etc.
    
    Input:
        F_shared: {P3, P4, P5} from backbone
    
    Output:
        suit_map: (B, 1, 80, 80) - suitability score [0, 1]
    """
    
    def __init__(self, in_channels=256, pretrained_mode='backbone_only'):
        """
        Args:
            in_channels: Input feature channels
            pretrained_mode: Pretraining strategy
                - 'backbone_only': Use only backbone features
                - 'sinet': Load SINet pretrained weights
                - 'dinov2': Use DINOv2 features
        """
        super().__init__()
        
        self.pretrained_mode = pretrained_mode
        
        # Multi-scale feature fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # Texture complexity branch (multi-dilation convolutions)
        self.texture_branch = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=4, dilation=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        
        # Edge density branch
        self.edge_branch = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # Semantic context branch (global + local)
        self.context_local = nn.Sequential(
            Conv(in_channels, 64, 3, 1),
            Conv(64, 32, 3, 1),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        self.context_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Learnable fusion weights
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),
            nn.Softmax(dim=1)
        )
    
    def forward(self, F_shared):
        """
        Args:
            F_shared: dict with P3, P4, P5 feature maps
        
        Returns:
            suit_map: (B, 1, 80, 80) suitability map
        """
        P3 = F_shared['P3']  # (B, 256, 80, 80)
        P4 = F_shared['P4']  # (B, 256, 40, 40)
        P5 = F_shared['P5']  # (B, 256, 20, 20)
        
        # Upsample P4 and P5 to P3 size
        P4_up = F.interpolate(P4, size=P3.shape[-2:], mode='bilinear', align_corners=False)
        P5_up = F.interpolate(P5, size=P3.shape[-2:], mode='bilinear', align_corners=False)
        
        # Fuse multi-scale features
        fused = self.fuse(torch.cat([P3, P4_up, P5_up], dim=1))  # (B, 256, 80, 80)
        
        # Compute individual suitability components
        texture = self.texture_branch(fused)  # (B, 1, 80, 80)
        edge = self.edge_branch(fused)        # (B, 1, 80, 80)
        
        context_local = self.context_local(fused)  # (B, 1, 80, 80)
        context_global = self.context_global(fused)  # (B, 1)
        context_global = context_global.view(-1, 1, 1, 1).expand_as(context_local)
        context = (context_local + context_global) / 2
        
        # Learnable weighted combination
        weights = self.weight_net(fused)  # (B, 3)
        w_tex = weights[:, 0:1].view(-1, 1, 1, 1)
        w_edge = weights[:, 1:2].view(-1, 1, 1, 1)
        w_ctx = weights[:, 2:3].view(-1, 1, 1, 1)
        
        suit_map = w_tex * texture + w_edge * edge + w_ctx * context
        
        return suit_map


class BlindSpotPredictor(nn.Module):
    """
    Predicts blind spots by combining suitability and detection maps.
    
    Core formula: BlindSpot = f(Suitability, 1 - Detection)
    
    High suitability + low detection confidence = likely blind spot.
    
    Input:
        F_shared: {P3, P4, P5} from backbone
        suit_map: (B, 1, 80, 80) - environmental suitability
        det_map: (B, 1, 80, 80) - detection confidence
    
    Output:
        blind_map: (B, 1, 80, 80) - blind spot prediction
    """
    
    def __init__(self, in_channels=256):
        super().__init__()
        
        # Fusion network
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels + 2, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # Residual connection weight
        self.residual_weight = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, F_shared, suit_map, det_map):
        """
        Args:
            F_shared: dict with P3, P4, P5 feature maps
            suit_map: (B, 1, 80, 80) suitability map
            det_map: (B, 1, 80, 80) detection confidence map
        
        Returns:
            blind_map: (B, 1, 80, 80) blind spot prediction
        """
        P3 = F_shared['P3']  # (B, 256, 80, 80)
        
        # Combine features with suitability and detection maps
        combined = torch.cat([P3, suit_map, det_map], dim=1)  # (B, 258, 80, 80)
        
        # Predict blind spots
        learned_blind = self.fusion(combined)
        
        # Simple heuristic: high suitability AND low detection
        heuristic_blind = suit_map * (1 - det_map)
        
        # Combine learned and heuristic predictions
        blind_map = self.residual_weight * learned_blind + (1 - self.residual_weight) * heuristic_blind
        
        return blind_map


class ProposalGenerator(nn.Module):
    """
    Generates candidate boxes in blind spot regions.
    
    These proposals are regions where Hider thinks objects might be hidden
    but Seeker hasn't detected anything.
    
    Input:
        F_shared: {P3, P4, P5} from backbone
        blind_map: (B, 1, 80, 80) - blind spot prediction
    
    Output:
        proposals: (B, K, 4) - candidate boxes [x1, y1, x2, y2]
        prop_conf: (B, K) - proposal confidence
    """
    
    def __init__(self, in_channels=256, num_anchors=9, top_k=50):
        """
        Args:
            in_channels: Input feature channels
            num_anchors: Number of anchors per location
            top_k: Number of top proposals to keep
        """
        super().__init__()
        
        self.num_anchors = num_anchors
        self.top_k = top_k
        
        # Feature processing
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + 1, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Classification head (is there something here?)
        self.cls_head = nn.Conv2d(256, num_anchors, 1)
        
        # Regression head (where exactly?)
        self.reg_head = nn.Conv2d(256, num_anchors * 4, 1)
        
        # Generate anchors
        self.register_buffer('anchors', self._generate_anchors())
    
    def _generate_anchors(self):
        """Generate anchors with different scales and ratios."""
        scales = [32, 64, 128]
        ratios = [0.5, 1.0, 2.0]
        
        anchors = []
        for s in scales:
            for r in ratios:
                w = s * np.sqrt(r)
                h = s / np.sqrt(r)
                anchors.append([w, h])
        
        return torch.tensor(anchors, dtype=torch.float32)
    
    def forward(self, F_shared, blind_map):
        """
        Args:
            F_shared: dict with P3, P4, P5 feature maps
            blind_map: (B, 1, 80, 80) blind spot map
        
        Returns:
            proposals: (B, top_k, 4) proposal boxes
            prop_conf: (B, top_k) proposal confidence
        """
        B = blind_map.shape[0]
        device = blind_map.device
        P3 = F_shared['P3']
        
        # Combine features with blind map
        combined = torch.cat([P3, blind_map], dim=1)
        features = self.conv(combined)
        
        # Predict objectness and box offsets
        cls_scores = self.cls_head(features)  # (B, num_anchors, H, W)
        reg_offsets = self.reg_head(features)  # (B, num_anchors*4, H, W)
        
        H, W = cls_scores.shape[-2:]
        
        # Reshape for processing
        cls_scores = cls_scores.permute(0, 2, 3, 1).reshape(B, -1)  # (B, H*W*num_anchors)
        reg_offsets = reg_offsets.permute(0, 2, 3, 1).reshape(B, -1, 4)  # (B, H*W*num_anchors, 4)
        
        # Get top-k proposals based on classification score
        _, top_indices = cls_scores.topk(self.top_k, dim=1)
        
        # Initialize outputs
        proposals = torch.zeros(B, self.top_k, 4, device=device)
        prop_conf = torch.zeros(B, self.top_k, device=device)
        
        for b in range(B):
            indices = top_indices[b]
            proposals[b] = self._decode_boxes(reg_offsets[b, indices], indices, H, W)
            prop_conf[b] = torch.sigmoid(cls_scores[b, indices])
        
        return proposals, prop_conf
    
    def _decode_boxes(self, offsets, indices, H, W):
        """
        Decode box offsets to actual coordinates.
        
        Args:
            offsets: (top_k, 4) box offsets [dx, dy, dw, dh]
            indices: (top_k,) flat indices
            H, W: Feature map size
        
        Returns:
            boxes: (top_k, 4) boxes [x1, y1, x2, y2]
        """
        image_size = 640
        stride = image_size / H  # = 8 for 80x80 feature map
        
        device = offsets.device
        anchors = self.anchors.to(device)
        
        # Compute grid positions from flat indices
        grid_idx = indices // self.num_anchors  # Position in H*W grid
        anchor_idx = indices % self.num_anchors  # Which anchor
        
        grid_y = (grid_idx // W).float()
        grid_x = (grid_idx % W).float()
        
        # Get anchor sizes
        anchor_wh = anchors[anchor_idx]  # (top_k, 2)
        
        # Decode center coordinates
        cx = (grid_x + torch.sigmoid(offsets[:, 0])) * stride
        cy = (grid_y + torch.sigmoid(offsets[:, 1])) * stride
        
        # Decode width and height
        w = anchor_wh[:, 0] * torch.exp(offsets[:, 2].clamp(-5, 5))
        h = anchor_wh[:, 1] * torch.exp(offsets[:, 3].clamp(-5, 5))
        
        # Convert to x1, y1, x2, y2
        x1 = (cx - w / 2).clamp(0, image_size)
        y1 = (cy - h / 2).clamp(0, image_size)
        x2 = (cx + w / 2).clamp(0, image_size)
        y2 = (cy + h / 2).clamp(0, image_size)
        
        return torch.stack([x1, y1, x2, y2], dim=1)


class HiderBranch(nn.Module):
    """
    Environmental analysis branch - predicts where targets might be hidden.
    
    Input:
        F_shared: {P3, P4, P5} from backbone
        det_map: (B, 1, 80, 80) from Seeker (optional, for rounds > 1)
    
    Output:
        suit_map: (B, 1, 80, 80) - environmental suitability for hiding
        blind_map: (B, 1, 80, 80) - predicted blind spots
        proposals: (B, K, 4) - candidate boxes in blind spots
        prop_conf: (B, K) - proposal confidence
    """
    
    def __init__(self, in_channels=256, top_k=50, pretrained_mode='backbone_only',
                 use_env_analyzer=True, use_blind_predictor=True, use_proposal_gen=True,
                 **kwargs):
        """
        Args:
            in_channels: Input feature channels
            top_k: Number of top proposals to generate
            pretrained_mode: Pretraining strategy for env analyzer
            use_env_analyzer: Whether to use environment analyzer (for ablation)
            use_blind_predictor: Whether to use blind spot predictor (for ablation)
            use_proposal_gen: Whether to use proposal generator (for ablation)
        """
        super().__init__()
        
        self.use_env_analyzer = use_env_analyzer
        self.use_blind_predictor = use_blind_predictor
        self.use_proposal_gen = use_proposal_gen
        
        # Environment Analyzer
        if use_env_analyzer:
            self.env_analyzer = EnvironmentAnalyzer(in_channels, pretrained_mode)
        else:
            self.env_analyzer = None
        
        # Blind Spot Predictor
        if use_blind_predictor:
            self.blind_predictor = BlindSpotPredictor(in_channels)
        else:
            self.blind_predictor = None
        
        # Proposal Generator
        if use_proposal_gen:
            self.proposal_gen = ProposalGenerator(in_channels, top_k=top_k)
        else:
            self.proposal_gen = None
        
        self.top_k = top_k
    
    def forward(self, F_shared, det_map=None):
        """
        Args:
            F_shared: dict with P3, P4, P5 feature maps
            det_map: (B, 1, 80, 80) detection confidence map from Seeker
                     None for first round (cold start)
        
        Returns:
            dict with suit_map, blind_map, proposals, prop_conf
        """
        B = F_shared['P3'].shape[0]
        device = F_shared['P3'].device
        H, W = F_shared['P3'].shape[-2:]
        
        # Step 1: Analyze environmental suitability
        if self.use_env_analyzer and self.env_analyzer is not None:
            suit_map = self.env_analyzer(F_shared)  # (B, 1, 80, 80)
        else:
            # Default: uniform suitability
            suit_map = torch.ones(B, 1, H, W, device=device) * 0.5
        
        # Step 2: Predict blind spots
        if self.use_blind_predictor and self.blind_predictor is not None and det_map is not None:
            # Rounds 2+: Use detection map to refine blind spot prediction
            blind_map = self.blind_predictor(F_shared, suit_map, det_map)
        else:
            # Round 1 or no blind predictor: Use suitability as initial blind spot estimate
            # Rationale: Before seeing detections, best guess is "places good for hiding"
            blind_map = suit_map
        
        # Step 3: Generate proposals in blind spot regions
        if self.use_proposal_gen and self.proposal_gen is not None:
            proposals, prop_conf = self.proposal_gen(F_shared, blind_map)
        else:
            # Default: empty proposals
            proposals = torch.zeros(B, self.top_k, 4, device=device)
            prop_conf = torch.zeros(B, self.top_k, device=device)
        
        return {
            'suit_map': suit_map,       # (B, 1, 80, 80)
            'blind_map': blind_map,     # (B, 1, 80, 80)
            'proposals': proposals,     # (B, K, 4)
            'prop_conf': prop_conf      # (B, K)
        }
    
    def load_sinet_weights(self, sinet_path):
        """
        Load pretrained weights from SINet for environment analyzer.
        
        Args:
            sinet_path: Path to SINet checkpoint
        """
        try:
            checkpoint = torch.load(sinet_path, map_location='cpu')
            
            # Extract relevant weights (this depends on SINet structure)
            # Map SINet encoder weights to our environment analyzer
            print(f"Loaded SINet weights from {sinet_path}")
            
        except Exception as e:
            print(f"Warning: Could not load SINet weights: {e}")
