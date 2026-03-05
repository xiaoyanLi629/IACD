"""
Iteration loss for convergence regularization.
Encourages consistency across rounds.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IterationLoss(nn.Module):
    """
    Iteration loss for convergence regularization.
    
    Core idea: Detection maps should converge across rounds.
    Later rounds should be refinements, not dramatic changes.
    
    L_iter = KL(det_t || det_{t-1}) for t > 1
    
    This encourages:
    - Stable detection across rounds
    - Progressive refinement rather than oscillation
    """
    
    def __init__(self, temperature=1.0, min_rounds=2):
        """
        Args:
            temperature: Temperature for softening distributions
            min_rounds: Minimum rounds before computing loss
        """
        super().__init__()
        
        self.temperature = temperature
        self.min_rounds = min_rounds
    
    def forward(self, seeker_outputs):
        """
        Compute iteration loss.
        
        Args:
            seeker_outputs: list of Seeker outputs (one per round)
        
        Returns:
            loss_dict: dict with loss components
        """
        num_rounds = len(seeker_outputs)
        
        if num_rounds < self.min_rounds:
            return {
                'loss': torch.tensor(0.0, device=seeker_outputs[0]['det_map'].device),
                'kl_loss': torch.tensor(0.0, device=seeker_outputs[0]['det_map'].device)
            }
        
        total_kl = torch.tensor(0.0, device=seeker_outputs[0]['det_map'].device)
        
        for t in range(1, num_rounds):
            det_prev = seeker_outputs[t - 1]['det_map']  # (B, 1, H, W)
            det_curr = seeker_outputs[t]['det_map']      # (B, 1, H, W)
            
            # Compute KL divergence
            kl = self._kl_divergence(det_curr, det_prev)
            total_kl += kl
        
        # Average over rounds
        total_kl = total_kl / (num_rounds - 1)
        
        return {
            'loss': total_kl,
            'kl_loss': total_kl
        }
    
    def _kl_divergence(self, p, q, eps=1e-7):
        """
        Compute KL divergence between two distributions.
        
        Args:
            p: (B, 1, H, W) current distribution
            q: (B, 1, H, W) previous distribution
            eps: Small constant for numerical stability
        
        Returns:
            kl: scalar KL divergence
        """
        # Clamp to avoid log(0)
        p = p.clamp(eps, 1 - eps)
        q = q.clamp(eps, 1 - eps)
        
        # KL(p || q) = p * log(p/q) + (1-p) * log((1-p)/(1-q))
        kl = p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
        
        return kl.mean()


class ConsistencyLoss(nn.Module):
    """
    Alternative: Simple consistency loss using MSE.
    Simpler than KL divergence, may be more stable.
    """
    
    def __init__(self, decay=0.9):
        """
        Args:
            decay: Exponential decay for weighting earlier rounds
        """
        super().__init__()
        
        self.decay = decay
        self.mse = nn.MSELoss(reduction='mean')
    
    def forward(self, seeker_outputs):
        """
        Compute consistency loss.
        
        Args:
            seeker_outputs: list of Seeker outputs (one per round)
        
        Returns:
            loss_dict: dict with loss components
        """
        num_rounds = len(seeker_outputs)
        
        if num_rounds < 2:
            return {
                'loss': torch.tensor(0.0, device=seeker_outputs[0]['det_map'].device),
                'mse_loss': torch.tensor(0.0, device=seeker_outputs[0]['det_map'].device)
            }
        
        total_mse = torch.tensor(0.0, device=seeker_outputs[0]['det_map'].device)
        
        for t in range(1, num_rounds):
            det_prev = seeker_outputs[t - 1]['det_map']
            det_curr = seeker_outputs[t]['det_map']
            
            # Weight by decay (earlier rounds matter less)
            weight = self.decay ** (num_rounds - t)
            
            mse = self.mse(det_curr, det_prev) * weight
            total_mse += mse
        
        return {
            'loss': total_mse,
            'mse_loss': total_mse
        }
