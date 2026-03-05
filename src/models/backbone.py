"""
Shared Backbone for IACD model.
Based on CSPDarknet53 + FPN architecture from YOLOv8.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import Conv, C2f, SPPF, FPN


class SharedBackbone(nn.Module):
    """
    Shared feature extractor for both Seeker and Hider branches.
    
    Architecture: CSPDarknet53 + Feature Pyramid Network
    
    Input:  (B, 3, 640, 640) - RGB image
    Output: {
        'P3': (B, 256, 80, 80),   # Small objects (stride 8)
        'P4': (B, 256, 40, 40),   # Medium objects (stride 16)
        'P5': (B, 256, 20, 20),   # Large objects (stride 32)
    }
    
    Total Parameters: ~13.7M
    """
    
    # Model size configurations (width_mult, depth_mult)
    SIZE_CONFIGS = {
        'n': (0.25, 0.33),  # YOLOv8n
        's': (0.50, 0.33),  # YOLOv8s (default)
        'm': (0.75, 0.67),  # YOLOv8m
        'l': (1.00, 1.00),  # YOLOv8l
        'x': (1.25, 1.00),  # YOLOv8x
    }
    
    def __init__(self, pretrained=True, width_mult=None, depth_mult=None, model_size='s'):
        """
        Args:
            pretrained: Whether to load pretrained weights
            width_mult: Width multiplier for channels (overrides model_size)
            depth_mult: Depth multiplier for blocks (overrides model_size)
            model_size: Model size 'n', 's', 'm', 'l', 'x' (for ablation study E)
        """
        super().__init__()
        
        self.model_size = model_size
        
        # Get size configuration
        if width_mult is None or depth_mult is None:
            if model_size not in self.SIZE_CONFIGS:
                raise ValueError(f"Unknown model_size: {model_size}. Choose from {list(self.SIZE_CONFIGS.keys())}")
            default_width, default_depth = self.SIZE_CONFIGS[model_size]
            width_mult = width_mult if width_mult is not None else default_width
            depth_mult = depth_mult if depth_mult is not None else default_depth
        
        self.width_mult = width_mult
        self.depth_mult = depth_mult
        
        # Calculate channels based on width multiplier
        base_channels = [64, 128, 256, 512]
        channels = [int(c * width_mult) for c in base_channels]
        
        # Calculate depths based on depth multiplier
        base_depths = [1, 2, 2, 1]
        depths = [max(1, int(d * depth_mult)) for d in base_depths]
        
        # Stem: Initial convolutions
        self.stem = nn.Sequential(
            Conv(3, channels[0] // 2, k=3, s=2),      # 640 -> 320
            Conv(channels[0] // 2, channels[0], k=3, s=2),  # 320 -> 160
        )
        
        # Stage 1: 160x160
        self.stage1 = C2f(channels[0], channels[0], n=depths[0], shortcut=True)
        self.down1 = Conv(channels[0], channels[1], k=3, s=2)  # 160 -> 80
        
        # Stage 2: 80x80 -> P3 source
        self.stage2 = C2f(channels[1], channels[1], n=depths[1], shortcut=True)
        self.down2 = Conv(channels[1], channels[2], k=3, s=2)  # 80 -> 40
        
        # Stage 3: 40x40 -> P4 source
        self.stage3 = C2f(channels[2], channels[2], n=depths[2], shortcut=True)
        self.down3 = Conv(channels[2], channels[3], k=3, s=2)  # 40 -> 20
        
        # Stage 4: 20x20 -> P5 source
        self.stage4 = C2f(channels[3], channels[3], n=depths[3], shortcut=True)
        self.sppf = SPPF(channels[3], channels[3], k=5)
        
        # Feature Pyramid Network
        self.fpn = FPN(
            in_channels=[channels[1], channels[2], channels[3]],
            out_channels=256
        )
        
        # Initialize weights
        self._init_weights()
        
        # Load pretrained weights if requested
        if pretrained:
            self._load_pretrained_weights()
    
    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def _load_pretrained_weights(self):
        """Load pretrained weights from YOLOv8."""
        import os
        from pathlib import Path
        
        try:
            from ultralytics import YOLO
            
            # Try to load from local checkpoints first
            project_root = Path(__file__).parent.parent.parent
            local_weights = project_root / 'checkpoints' / 'baselines' / 'yolov8s.pt'
            
            if local_weights.exists():
                # Load from local checkpoint
                yolo = YOLO(str(local_weights))
                print(f"Loading pretrained weights from local: {local_weights}")
            else:
                # Fallback to downloading (will save to current directory)
                # Set download directory to checkpoints folder
                download_dir = project_root / 'checkpoints' / 'baselines'
                download_dir.mkdir(parents=True, exist_ok=True)
                
                # Change to download directory temporarily
                original_dir = os.getcwd()
                os.chdir(str(download_dir))
                try:
                    yolo = YOLO('yolov8s.pt')
                finally:
                    os.chdir(original_dir)
                print(f"Downloaded pretrained weights to: {download_dir / 'yolov8s.pt'}")
            
            yolo_state = yolo.model.state_dict()
            
            # Map weights from YOLOv8 to our backbone
            self._map_yolo_weights(yolo_state)
            print("Loaded pretrained weights from YOLOv8s")
            
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
            print("Using random initialization")
    
    def _map_yolo_weights(self, yolo_state):
        """Map YOLOv8 weights to our backbone structure."""
        # This is a simplified mapping - adjust based on actual YOLOv8 structure
        own_state = self.state_dict()
        
        # Create mapping between YOLOv8 layers and our layers
        # YOLOv8 backbone structure varies, so we do partial loading
        loaded = 0
        for name, param in own_state.items():
            # Try to find matching parameter in YOLOv8
            for yolo_name, yolo_param in yolo_state.items():
                if param.shape == yolo_param.shape:
                    # Check if names are similar enough
                    if self._is_compatible_layer(name, yolo_name):
                        own_state[name] = yolo_param
                        loaded += 1
                        break
        
        self.load_state_dict(own_state, strict=False)
        print(f"Loaded {loaded} parameters from YOLOv8")
    
    def _is_compatible_layer(self, own_name, yolo_name):
        """Check if layer names are compatible for weight transfer."""
        # Simple heuristic: check if key parts match
        own_parts = own_name.split('.')
        yolo_parts = yolo_name.split('.')
        
        # Match based on layer type and position
        if 'conv' in own_name.lower() and 'conv' in yolo_name.lower():
            return True
        if 'bn' in own_name.lower() and 'bn' in yolo_name.lower():
            return True
        
        return False
    
    def forward(self, x):
        """
        Forward pass through backbone.
        
        Args:
            x: Input tensor (B, 3, 640, 640)
        
        Returns:
            dict with P3, P4, P5 feature maps
        """
        # Stem
        x = self.stem(x)  # (B, 64, 160, 160)
        
        # Stage 1
        x = self.stage1(x)  # (B, 64, 160, 160)
        x = self.down1(x)   # (B, 128, 80, 80)
        
        # Stage 2 -> C3
        c3 = self.stage2(x)  # (B, 128, 80, 80)
        x = self.down2(c3)   # (B, 256, 40, 40)
        
        # Stage 3 -> C4
        c4 = self.stage3(x)  # (B, 256, 40, 40)
        x = self.down3(c4)   # (B, 512, 20, 20)
        
        # Stage 4 -> C5
        x = self.stage4(x)
        c5 = self.sppf(x)    # (B, 512, 20, 20)
        
        # FPN
        features = self.fpn({'c3': c3, 'c4': c4, 'c5': c5})
        
        return {
            'P3': features['p3'],  # (B, 256, 80, 80)
            'P4': features['p4'],  # (B, 256, 40, 40)
            'P5': features['p5'],  # (B, 256, 20, 20)
        }
    
    def get_output_channels(self):
        """Return output channels for each feature level."""
        return {'P3': 256, 'P4': 256, 'P5': 256}
    
    def get_output_strides(self):
        """Return stride for each feature level."""
        return {'P3': 8, 'P4': 16, 'P5': 32}


class BackboneWithYOLO(nn.Module):
    """
    Alternative backbone that directly uses YOLOv8's backbone.
    More reliable weight loading but less flexible.
    """
    
    def __init__(self, model_size='s'):
        """
        Args:
            model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
        """
        super().__init__()
        
        import os
        from pathlib import Path
        from ultralytics import YOLO
        
        # Try to load from local checkpoints first
        project_root = Path(__file__).parent.parent.parent
        model_name = f'yolov8{model_size}.pt'
        local_weights = project_root / 'checkpoints' / 'baselines' / model_name
        
        if local_weights.exists():
            self.yolo = YOLO(str(local_weights))
        else:
            # Fallback to downloading to checkpoints folder
            download_dir = project_root / 'checkpoints' / 'baselines'
            download_dir.mkdir(parents=True, exist_ok=True)
            original_dir = os.getcwd()
            os.chdir(str(download_dir))
            try:
                self.yolo = YOLO(model_name)
            finally:
                os.chdir(original_dir)
        
        # Extract backbone
        self.backbone = self.yolo.model.model[:10]  # First 10 layers are backbone
        
        # Freeze backbone initially
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Add projection layers to get consistent output channels
        self.proj_p3 = Conv(128, 256, 1)  # Adjust channels based on model size
        self.proj_p4 = Conv(256, 256, 1)
        self.proj_p5 = Conv(512, 256, 1)
    
    def forward(self, x):
        """Forward pass using YOLOv8 backbone."""
        features = []
        
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            # Collect features at specific layers
            if i in [4, 6, 9]:  # P3, P4, P5 positions
                features.append(x)
        
        # Project to consistent channels
        p3 = self.proj_p3(features[0])
        p4 = self.proj_p4(features[1])
        p5 = self.proj_p5(features[2])
        
        return {'P3': p3, 'P4': p4, 'P5': p5}
    
    def unfreeze(self, layers='all'):
        """Unfreeze backbone layers for fine-tuning."""
        if layers == 'all':
            for param in self.backbone.parameters():
                param.requires_grad = True
        elif isinstance(layers, int):
            # Unfreeze last n layers
            for i, layer in enumerate(self.backbone):
                if i >= len(self.backbone) - layers:
                    for param in layer.parameters():
                        param.requires_grad = True
