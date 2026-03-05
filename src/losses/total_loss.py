"""
Total loss combining all IACD loss components.
"""

import torch
import torch.nn as nn

from .detection_loss import DetectionLoss
from .blind_loss import BlindSpotLoss
from .adversarial_loss import AdversarialLoss
from .iteration_loss import IterationLoss


class IADCLoss(nn.Module):
    """
    Combined IACD loss.
    
    L_total = λ_det * L_det + λ_blind * L_blind + λ_adv * L_adv + λ_iter * L_iter
    
    Different loss components are used in different training stages:
    - Stage 1 (Seeker pretraining): L_det only
    - Stage 2 (Hider initialization): L_blind only
    - Stage 3 (Joint training): All losses
    """
    
    def __init__(self, 
                 num_classes=1,
                 lambda_det=1.0,
                 lambda_blind=0.5,
                 lambda_adv=0.3,
                 lambda_iter=0.2):
        """
        Args:
            num_classes: Number of object classes
            lambda_det: Weight for detection loss
            lambda_blind: Weight for blind spot loss
            lambda_adv: Weight for adversarial loss
            lambda_iter: Weight for iteration loss
        """
        super().__init__()
        
        self.lambda_det = lambda_det
        self.lambda_blind = lambda_blind
        self.lambda_adv = lambda_adv
        self.lambda_iter = lambda_iter
        
        # Initialize loss components
        self.det_loss = DetectionLoss(num_classes=num_classes)
        self.blind_loss = BlindSpotLoss()
        self.adv_loss = AdversarialLoss()
        self.iter_loss = IterationLoss()
    
    def forward(self, model_output, targets, stage='joint'):
        """
        Compute total loss.
        
        Args:
            model_output: dict from IACD model
            targets: dict with ground truth
            stage: 'seeker', 'hider', or 'joint'
        
        Returns:
            loss_dict: dict with total loss and components
        """
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=targets['bboxes'].device)
        
        if stage == 'seeker':
            # Stage 1: Only detection loss
            seeker_out = model_output['seeker_outputs'][-1]
            det_loss_dict = self.det_loss(
                seeker_out, targets, 
                raw_outputs=seeker_out.get('raw_outputs')
            )
            
            total_loss = self.lambda_det * det_loss_dict['loss']
            loss_dict.update({f'det_{k}': v for k, v in det_loss_dict.items()})
        
        elif stage == 'hider':
            # Stage 2: Only blind spot loss
            seeker_out = model_output['seeker_outputs'][-1]
            hider_out = model_output['hider_outputs'][-1]
            
            blind_loss_dict = self.blind_loss(
                hider_out, seeker_out, targets, 
                training_stage='hider'
            )
            
            total_loss = self.lambda_blind * blind_loss_dict['loss']
            loss_dict.update({f'blind_{k}': v for k, v in blind_loss_dict.items()})
        
        else:  # joint
            # Stage 3: All losses
            seeker_outputs = model_output['seeker_outputs']
            hider_outputs = model_output['hider_outputs']
            
            seeker_out = seeker_outputs[-1]
            hider_out = hider_outputs[-1]
            
            # Detection loss
            det_loss_dict = self.det_loss(
                seeker_out, targets,
                raw_outputs=seeker_out.get('raw_outputs')
            )
            total_loss += self.lambda_det * det_loss_dict['loss']
            loss_dict.update({f'det_{k}': v for k, v in det_loss_dict.items()})
            
            # Blind spot loss
            blind_loss_dict = self.blind_loss(
                hider_out, seeker_out, targets,
                training_stage='joint'
            )
            total_loss += self.lambda_blind * blind_loss_dict['loss']
            loss_dict.update({f'blind_{k}': v for k, v in blind_loss_dict.items()})
            
            # Adversarial loss
            adv_loss_dict = self.adv_loss(seeker_out, hider_out, targets)
            total_loss += self.lambda_adv * adv_loss_dict['loss']
            loss_dict.update({f'adv_{k}': v for k, v in adv_loss_dict.items()})
            
            # Iteration loss
            iter_loss_dict = self.iter_loss(seeker_outputs)
            total_loss += self.lambda_iter * iter_loss_dict['loss']
            loss_dict.update({f'iter_{k}': v for k, v in iter_loss_dict.items()})
        
        loss_dict['total_loss'] = total_loss
        
        return loss_dict
    
    def update_weights(self, epoch, total_epochs):
        """
        Optionally update loss weights during training.
        
        Args:
            epoch: Current epoch
            total_epochs: Total training epochs
        """
        # Example: Gradually increase blind loss weight
        progress = epoch / total_epochs
        
        # Warm up blind loss
        if progress < 0.3:
            self.lambda_blind = 0.5 * (progress / 0.3)
        else:
            self.lambda_blind = 0.5


class SeekerOnlyLoss(nn.Module):
    """
    Loss for Seeker-only training (Stage 1).
    Simplified wrapper around DetectionLoss.
    """
    
    def __init__(self, num_classes=1):
        super().__init__()
        self.det_loss = DetectionLoss(num_classes=num_classes)
    
    def forward(self, seeker_output, targets):
        """
        Compute Seeker-only loss.
        
        Args:
            seeker_output: dict from Seeker branch
            targets: dict with ground truth
        
        Returns:
            loss_dict: dict with loss components
        """
        return self.det_loss(
            seeker_output, targets,
            raw_outputs=seeker_output.get('raw_outputs')
        )


class HiderOnlyLoss(nn.Module):
    """
    Loss for Hider-only training (Stage 2 or COD10K pretraining).
    """
    
    def __init__(self):
        super().__init__()
        self.blind_loss = BlindSpotLoss()
    
    def forward(self, hider_output, seeker_output, targets):
        """
        Compute Hider-only loss.
        
        Args:
            hider_output: dict from Hider branch
            seeker_output: dict from Seeker branch (for FN computation)
            targets: dict with ground truth
        
        Returns:
            loss_dict: dict with loss components
        """
        return self.blind_loss(
            hider_output, seeker_output, targets,
            training_stage='hider'
        )
