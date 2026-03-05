"""
Learning rate schedulers for IACD training.
"""

import math
import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineScheduler(_LRScheduler):
    """
    Learning rate scheduler with linear warmup and cosine annealing.
    
    lr = warmup_lr + (base_lr - warmup_lr) * (epoch / warmup_epochs)  for epoch < warmup_epochs
    lr = eta_min + (base_lr - eta_min) * (1 + cos(pi * (epoch - warmup) / (total - warmup))) / 2
    """
    
    def __init__(self, optimizer, warmup_epochs=5, total_epochs=100, 
                 eta_min=1e-6, warmup_start_lr=1e-7, last_epoch=-1):
        """
        Args:
            optimizer: Optimizer
            warmup_epochs: Number of warmup epochs
            total_epochs: Total number of epochs
            eta_min: Minimum learning rate
            warmup_start_lr: Starting learning rate for warmup
            last_epoch: Last epoch (for resuming)
        """
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.warmup_start_lr = warmup_start_lr
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """Get learning rates for all parameter groups."""
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / max(1, self.warmup_epochs)
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * alpha
                for base_lr in self.base_lrs
            ]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            return [
                self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2
                for base_lr in self.base_lrs
            ]


class WarmupStepScheduler(_LRScheduler):
    """
    Learning rate scheduler with warmup and step decay.
    """
    
    def __init__(self, optimizer, warmup_epochs=5, milestones=[100, 150, 200],
                 gamma=0.1, warmup_start_lr=1e-7, last_epoch=-1):
        """
        Args:
            optimizer: Optimizer
            warmup_epochs: Number of warmup epochs
            milestones: Epochs at which to decay lr
            gamma: Decay factor
            warmup_start_lr: Starting learning rate for warmup
            last_epoch: Last epoch (for resuming)
        """
        self.warmup_epochs = warmup_epochs
        self.milestones = milestones
        self.gamma = gamma
        self.warmup_start_lr = warmup_start_lr
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """Get learning rates for all parameter groups."""
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / max(1, self.warmup_epochs)
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * alpha
                for base_lr in self.base_lrs
            ]
        else:
            # Step decay
            decay = 1.0
            for milestone in self.milestones:
                if self.last_epoch >= milestone:
                    decay *= self.gamma
            
            return [base_lr * decay for base_lr in self.base_lrs]


class OneCycleLR:
    """
    One Cycle learning rate policy wrapper.
    """
    
    def __init__(self, optimizer, max_lr, total_steps, pct_start=0.3,
                 div_factor=25, final_div_factor=1e4):
        """
        Args:
            optimizer: Optimizer
            max_lr: Maximum learning rate
            total_steps: Total number of training steps
            pct_start: Percentage of cycle spent increasing lr
            div_factor: Initial lr = max_lr / div_factor
            final_div_factor: Final lr = max_lr / final_div_factor
        """
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=pct_start,
            div_factor=div_factor,
            final_div_factor=final_div_factor
        )
    
    def step(self):
        self.scheduler.step()
    
    def get_last_lr(self):
        return self.scheduler.get_last_lr()
