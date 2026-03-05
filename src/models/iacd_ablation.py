"""
IACD Ablation Model Variants
============================

This module provides configurable IACD variants for ablation studies:
- Ablation A: Module contribution (progressive component addition)
- Ablation B: Iteration rounds
- Ablation C: Hint quality
- Ablation D: Loss weights (handled in loss function)
- Ablation E: Backbone size
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Literal

from .backbone import SharedBackbone
from .seeker import SeekerBranch
from .hider import HiderBranch
from .negotiator import Negotiator, IterativeInteraction


class IADCAblation(nn.Module):
    """
    Configurable IACD model for ablation studies.
    
    Supports:
    - Selective component enabling/disabling
    - Different numbers of iteration rounds
    - Different hint modes (learned, random, inverted, none)
    - Different backbone sizes
    """
    
    def __init__(
        self,
        num_classes: int = 1,
        num_rounds: int = 3,
        pretrained_backbone: bool = True,
        backbone_size: str = 's',
        # Ablation A: Component flags
        use_seeker: bool = True,
        use_hider: bool = True,
        use_negotiator: bool = True,
        use_attention_mod: bool = True,
        hider_components: Optional[Dict[str, bool]] = None,
        # Ablation C: Hint mode
        hint_mode: Literal['learned', 'random', 'inverted', 'none'] = 'learned',
        **kwargs
    ):
        """
        Args:
            num_classes: Number of detection classes
            num_rounds: Number of Seeker-Hider interaction rounds (Ablation B)
            pretrained_backbone: Whether to use pretrained backbone
            backbone_size: Backbone size 'n', 's', 'm', 'l', 'x' (Ablation E)
            use_seeker: Enable Seeker branch
            use_hider: Enable Hider branch (Ablation A)
            use_negotiator: Enable Negotiator (Ablation A)
            use_attention_mod: Enable attention modulation (Ablation A)
            hider_components: Dict specifying which Hider components to use
            hint_mode: How to generate hint for Seeker (Ablation C)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.num_rounds = num_rounds
        self.backbone_size = backbone_size
        self.use_seeker = use_seeker
        self.use_hider = use_hider
        self.use_negotiator = use_negotiator
        self.use_attention_mod = use_attention_mod
        self.hint_mode = hint_mode
        
        # Default Hider components
        if hider_components is None:
            hider_components = {
                'env_analyzer': True,
                'blind_predictor': True,
                'proposal_gen': True
            }
        self.hider_components = hider_components
        
        # Build backbone
        self.backbone = SharedBackbone(
            pretrained=pretrained_backbone,
            model_size=backbone_size
        )
        
        # Build Seeker
        if use_seeker:
            self.seeker = SeekerBranch(
                num_classes=num_classes,
                use_attention_mod=use_attention_mod,
                **kwargs
            )
        else:
            self.seeker = None
        
        # Build Hider (if enabled)
        if use_hider:
            self.hider = HiderBranch(
                in_channels=256,
                use_env_analyzer=hider_components.get('env_analyzer', True),
                use_blind_predictor=hider_components.get('blind_predictor', True),
                use_proposal_gen=hider_components.get('proposal_gen', True),
                **kwargs
            )
        else:
            self.hider = None
        
        # Build Negotiator (if enabled)
        if use_negotiator and use_hider:
            self.negotiator = Negotiator(**kwargs)
        else:
            self.negotiator = None
        
        # Round weights for iteration
        if num_rounds > 0:
            self.round_weights = nn.Parameter(torch.ones(num_rounds) / num_rounds)
        else:
            self.round_weights = None
        
        self._print_config()
    
    def _print_config(self):
        """Print ablation configuration."""
        print(f"\nIACD Ablation Configuration:")
        print(f"  Backbone size: {self.backbone_size}")
        print(f"  Num rounds: {self.num_rounds}")
        print(f"  Use Seeker: {self.use_seeker}")
        print(f"  Use Hider: {self.use_hider}")
        print(f"  Use Negotiator: {self.use_negotiator}")
        print(f"  Use Attention Mod: {self.use_attention_mod}")
        print(f"  Hint mode: {self.hint_mode}")
        if self.use_hider:
            print(f"  Hider components: {self.hider_components}")
        
        # Count parameters
        total_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"  Total parameters: {total_params:.2f}M\n")
    
    def _generate_hint(self, blind_map: torch.Tensor, batch_size: int, 
                       height: int, width: int, device: torch.device) -> Optional[torch.Tensor]:
        """
        Generate hint based on hint_mode (Ablation C).
        
        Args:
            blind_map: Learned blind map from Hider (B, 1, H, W)
            batch_size, height, width: Dimensions
            device: Target device
        
        Returns:
            hint: Hint tensor or None
        """
        if self.hint_mode == 'none':
            return None
        
        elif self.hint_mode == 'random':
            # Random noise as hint
            return torch.rand(batch_size, 1, height, width, device=device)
        
        elif self.hint_mode == 'inverted':
            # Inverted blind map (wrong guidance)
            if blind_map is not None:
                return 1.0 - blind_map
            else:
                return torch.rand(batch_size, 1, height, width, device=device)
        
        else:  # 'learned'
            return blind_map
    
    def forward(self, images: torch.Tensor, return_intermediate: bool = True) -> Dict:
        """
        Forward pass with ablation support.
        
        Args:
            images: Input images (B, 3, H, W)
            return_intermediate: Whether to return intermediate outputs
        
        Returns:
            output: Dict with detection results and auxiliary outputs
        """
        B = images.shape[0]
        device = images.device
        
        # Extract backbone features
        F_shared = self.backbone(images)
        
        # Initialize outputs
        seeker_outputs = []
        hider_outputs = []
        
        blind_hint = None
        det_map = None
        
        # Special case: 0 rounds (parallel, no interaction)
        if self.num_rounds == 0:
            # Run Seeker without hint
            if self.seeker:
                seeker_out = self.seeker(F_shared, blind_hint=None)
                seeker_outputs.append(seeker_out)
                det_map = seeker_out.get('det_map')
            
            # Run Hider without det_map
            if self.hider:
                hider_out = self.hider(F_shared, det_map=None)
                hider_outputs.append(hider_out)
            
        else:
            # Iterative interaction
            for round_idx in range(self.num_rounds):
                # Seeker forward
                if self.seeker:
                    # Generate hint based on mode
                    if round_idx > 0 and self.use_attention_mod and hider_outputs:
                        blind_map = hider_outputs[-1].get('blind_map')
                        blind_hint = self._generate_hint(
                            blind_map, B, 80, 80, device
                        )
                    else:
                        blind_hint = None
                    
                    seeker_out = self.seeker(F_shared, blind_hint=blind_hint)
                    seeker_outputs.append(seeker_out)
                    det_map = seeker_out.get('det_map')
                
                # Hider forward
                if self.hider:
                    hider_out = self.hider(F_shared, det_map=det_map)
                    hider_outputs.append(hider_out)
        
        # Negotiator fusion
        if self.negotiator and seeker_outputs and hider_outputs:
            output = self.negotiator(
                seeker_outputs, 
                hider_outputs, 
                self.round_weights if self.round_weights is not None else torch.ones(1, device=device)
            )
        elif seeker_outputs:
            # No negotiator, use last Seeker output
            final_seeker = seeker_outputs[-1]
            output = {
                'boxes': final_seeker['boxes'],
                'conf': final_seeker['conf'],
                'cls': final_seeker.get('cls', final_seeker['conf']),
                'types': [torch.zeros(len(b), dtype=torch.long, device=device) 
                         for b in final_seeker['boxes']],
            }
            if hider_outputs:
                output['suit_map'] = hider_outputs[-1].get('suit_map')
                output['blind_map'] = hider_outputs[-1].get('blind_map')
        else:
            raise ValueError("At least Seeker must be enabled")
        
        # Add intermediate outputs
        if return_intermediate:
            output['seeker_outputs'] = seeker_outputs
            output['hider_outputs'] = hider_outputs
            output['round_weights'] = self.round_weights
            output['F_shared'] = F_shared
        
        return output
    
    def forward_seeker_only(self, images: torch.Tensor) -> Dict:
        """Forward pass through Seeker only (no Hider guidance)."""
        F_shared = self.backbone(images)
        if self.seeker:
            return self.seeker(F_shared, blind_hint=None)
        else:
            raise ValueError("Seeker is not enabled")
    
    def forward_hider_only(self, images: torch.Tensor, det_map: Optional[torch.Tensor] = None) -> Dict:
        """Forward pass through Hider only."""
        F_shared = self.backbone(images)
        if self.hider:
            return self.hider(F_shared, det_map=det_map)
        else:
            raise ValueError("Hider is not enabled")
    
    # Parameter management methods
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_seeker(self):
        """Freeze Seeker parameters."""
        if self.seeker:
            for param in self.seeker.parameters():
                param.requires_grad = False
    
    def unfreeze_seeker(self):
        """Unfreeze Seeker parameters."""
        if self.seeker:
            for param in self.seeker.parameters():
                param.requires_grad = True
    
    def freeze_hider(self):
        """Freeze Hider parameters."""
        if self.hider:
            for param in self.hider.parameters():
                param.requires_grad = False
    
    def unfreeze_hider(self):
        """Unfreeze Hider parameters."""
        if self.hider:
            for param in self.hider.parameters():
                param.requires_grad = True


def create_ablation_model(ablation_type: str, config_name: str, **kwargs) -> IADCAblation:
    """
    Factory function to create ablation model variants.
    
    Args:
        ablation_type: 'A', 'B', 'C', 'D', or 'E'
        config_name: Configuration name within the ablation type
        **kwargs: Additional arguments
    
    Returns:
        IADCAblation model
    """
    
    # Ablation A: Module contribution
    if ablation_type == 'A':
        configs = {
            'seeker_only': {
                'use_seeker': True, 'use_hider': False, 'use_negotiator': False,
                'use_attention_mod': False, 'num_rounds': 1
            },
            'with_env_analyzer': {
                'use_seeker': True, 'use_hider': True, 'use_negotiator': False,
                'use_attention_mod': False, 'num_rounds': 1,
                'hider_components': {'env_analyzer': True, 'blind_predictor': False, 'proposal_gen': False}
            },
            'with_blind_predictor': {
                'use_seeker': True, 'use_hider': True, 'use_negotiator': False,
                'use_attention_mod': False, 'num_rounds': 1,
                'hider_components': {'env_analyzer': True, 'blind_predictor': True, 'proposal_gen': False}
            },
            'with_proposal_gen': {
                'use_seeker': True, 'use_hider': True, 'use_negotiator': True,
                'use_attention_mod': False, 'num_rounds': 1,
                'hider_components': {'env_analyzer': True, 'blind_predictor': True, 'proposal_gen': True}
            },
            'with_attention_mod': {
                'use_seeker': True, 'use_hider': True, 'use_negotiator': True,
                'use_attention_mod': True, 'num_rounds': 1,
                'hider_components': {'env_analyzer': True, 'blind_predictor': True, 'proposal_gen': True}
            },
            'full_iacd': {
                'use_seeker': True, 'use_hider': True, 'use_negotiator': True,
                'use_attention_mod': True, 'num_rounds': 3,
                'hider_components': {'env_analyzer': True, 'blind_predictor': True, 'proposal_gen': True}
            },
        }
    
    # Ablation B: Iteration rounds
    elif ablation_type == 'B':
        configs = {
            'rounds_0': {'num_rounds': 0},
            'rounds_1': {'num_rounds': 1},
            'rounds_2': {'num_rounds': 2},
            'rounds_3': {'num_rounds': 3},
            'rounds_5': {'num_rounds': 5},
        }
    
    # Ablation C: Hint quality
    elif ablation_type == 'C':
        configs = {
            'no_hint': {'hint_mode': 'none'},
            'random_hint': {'hint_mode': 'random'},
            'inverted_hint': {'hint_mode': 'inverted'},
            'learned_hint': {'hint_mode': 'learned'},
        }
    
    # Ablation E: Backbone size
    elif ablation_type == 'E':
        configs = {
            'small': {'backbone_size': 'n'},
            'medium': {'backbone_size': 's'},
            'large': {'backbone_size': 'm'},
        }
    
    else:
        raise ValueError(f"Unknown ablation type: {ablation_type}")
    
    if config_name not in configs:
        raise ValueError(f"Unknown config '{config_name}' for ablation {ablation_type}. "
                        f"Available: {list(configs.keys())}")
    
    # Merge config with kwargs
    model_kwargs = {**configs[config_name], **kwargs}
    
    return IADCAblation(**model_kwargs)


if __name__ == "__main__":
    # Test ablation models
    print("Testing Ablation Models...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.randn(2, 3, 640, 640).to(device)
    
    # Test Ablation A configurations
    print("\n" + "="*60)
    print("Ablation A: Module Contribution")
    print("="*60)
    
    for config in ['seeker_only', 'with_env_analyzer', 'full_iacd']:
        model = create_ablation_model('A', config, num_classes=1, pretrained_backbone=False)
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            output = model(x)
        
        print(f"  {config}: boxes shape = {[len(b) for b in output['boxes']]}")
    
    # Test Ablation B configurations
    print("\n" + "="*60)
    print("Ablation B: Iteration Rounds")
    print("="*60)
    
    for config in ['rounds_1', 'rounds_3', 'rounds_5']:
        model = create_ablation_model('B', config, num_classes=1, pretrained_backbone=False)
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            output = model(x)
        
        print(f"  {config}: rounds = {model.num_rounds}")
    
    # Test Ablation C configurations
    print("\n" + "="*60)
    print("Ablation C: Hint Quality")
    print("="*60)
    
    for config in ['no_hint', 'random_hint', 'learned_hint']:
        model = create_ablation_model('C', config, num_classes=1, pretrained_backbone=False)
        model = model.to(device)
        model.eval()
        
        with torch.no_grad():
            output = model(x)
        
        print(f"  {config}: hint_mode = {model.hint_mode}")
    
    print("\n✓ All ablation model tests passed!")
