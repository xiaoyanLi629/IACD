"""
IACD Trainer with three-stage training protocol.
"""

import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path

from ..models import IACD
from ..losses import IADCLoss, SeekerOnlyLoss, HiderOnlyLoss
from ..data import create_dataloader
from .scheduler import WarmupCosineScheduler


class Trainer:
    """
    IACD Trainer implementing three-stage training protocol:
    
    Stage 1: Seeker Pretraining (epochs 1-100)
        - Train backbone + Seeker with standard detection loss
        - Hider is frozen
    
    Stage 2: Hider Initialization (epochs 101-150)
        - Freeze Seeker, train Hider
        - Use Seeker's false negatives as supervision
    
    Stage 3: Joint Training (epochs 151-230)
        - Train all modules together
        - Full IACD loss
    """
    
    def __init__(self, config, model=None, device='cuda'):
        """
        Args:
            config: Configuration object
            model: IACD model (optional, will create if not provided)
            device: Training device
        """
        self.config = config
        self.device = device
        
        # Create model if not provided
        if model is None:
            self.model = IACD(
                num_classes=config.model.seeker.num_classes,
                num_rounds=config.model.iteration.num_rounds,
            ).to(device)
        else:
            self.model = model.to(device)
        
        # Loss functions for different stages
        self.loss_fn = IADCLoss(
            num_classes=config.model.seeker.num_classes,
            lambda_det=config.training.loss_weights.det,
            lambda_blind=config.training.loss_weights.blind,
            lambda_adv=config.training.loss_weights.adv,
            lambda_iter=config.training.loss_weights.iter,
        )
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.scaler = GradScaler()
        
        # Paths
        self.checkpoint_dir = Path(config.paths.checkpoints) / 'iacd'
        self.log_dir = Path(config.paths.logs)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Tensorboard
        self.writer = SummaryWriter(log_dir=str(self.log_dir / 'iacd'))
    
    def train(self, train_loader, val_loader=None):
        """
        Run full three-stage training.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
        """
        config = self.config.training
        
        print("=" * 60)
        print("Starting IACD Training")
        print("=" * 60)
        
        # Stage 1: Seeker Pretraining
        print("\n" + "=" * 60)
        print("Stage 1: Seeker Pretraining")
        print("=" * 60)
        self._train_stage(
            train_loader, val_loader,
            stage='seeker',
            start_epoch=1,
            end_epoch=config.stage1_epochs,
        )
        
        # Stage 2: Hider Initialization
        print("\n" + "=" * 60)
        print("Stage 2: Hider Initialization")
        print("=" * 60)
        self._train_stage(
            train_loader, val_loader,
            stage='hider',
            start_epoch=config.stage1_epochs + 1,
            end_epoch=config.stage1_epochs + config.stage2_epochs,
        )
        
        # Stage 3: Joint Training
        print("\n" + "=" * 60)
        print("Stage 3: Joint Training")
        print("=" * 60)
        self._train_stage(
            train_loader, val_loader,
            stage='joint',
            start_epoch=config.stage1_epochs + config.stage2_epochs + 1,
            end_epoch=config.epochs,
        )
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print(f"Best metric: {self.best_metric:.4f}")
        print("=" * 60)
        
        self.writer.close()
    
    def _train_stage(self, train_loader, val_loader, stage, start_epoch, end_epoch):
        """
        Train a single stage.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            stage: 'seeker', 'hider', or 'joint'
            start_epoch: Starting epoch
            end_epoch: Ending epoch
        """
        # Configure model for this stage
        self._configure_model_for_stage(stage)
        
        # Create optimizer for this stage
        optimizer = self._create_optimizer(stage)
        
        # Create scheduler
        num_epochs = end_epoch - start_epoch + 1
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=min(5, num_epochs // 10),
            total_epochs=num_epochs,
            eta_min=self.config.training.scheduler.eta_min
        )
        
        for epoch in range(start_epoch, end_epoch + 1):
            self.current_epoch = epoch
            
            # Training
            train_loss = self._train_epoch(train_loader, optimizer, stage)
            
            # Update scheduler
            scheduler.step()
            
            # Logging
            lr = optimizer.param_groups[0]['lr']
            self.writer.add_scalar(f'{stage}/train_loss', train_loss, epoch)
            self.writer.add_scalar(f'{stage}/learning_rate', lr, epoch)
            
            # Validation
            if val_loader is not None and epoch % 5 == 0:
                val_metrics = self._validate(val_loader, stage)
                
                for name, value in val_metrics.items():
                    self.writer.add_scalar(f'{stage}/val_{name}', value, epoch)
                
                # Save best model
                if val_metrics.get('mAP', 0) > self.best_metric:
                    self.best_metric = val_metrics['mAP']
                    self._save_checkpoint(f'best_{stage}.pt', val_metrics)
            
            # Save periodic checkpoint
            if epoch % self.config.logging.save_interval == 0:
                self._save_checkpoint(f'epoch_{epoch}.pt')
            
            # Print progress
            print(f"Epoch {epoch}/{end_epoch} | Stage: {stage} | "
                  f"Loss: {train_loss:.4f} | LR: {lr:.6f}")
        
        # Save stage checkpoint
        self._save_checkpoint(f'{stage}_final.pt')
    
    def _train_epoch(self, train_loader, optimizer, stage):
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            optimizer: Optimizer
            stage: Training stage
        
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f'Training ({stage})')
        
        nan_count = 0
        for batch in pbar:
            # Move to device
            images = batch['images'].to(self.device)
            targets = {
                'bboxes': batch['bboxes'].to(self.device),
                'labels': batch['labels'].to(self.device),
                'num_boxes': batch['num_boxes'].to(self.device),
            }

            # Forward pass with mixed precision
            with autocast():
                if stage == 'seeker':
                    output = self.model.forward_seeker_only(images)
                    output = {'seeker_outputs': [output], 'hider_outputs': [{}]}
                elif stage == 'hider':
                    with torch.no_grad():
                        seeker_out = self.model.forward_seeker_only(images)
                    hider_out = self.model.forward_hider_only(images, seeker_out.get('det_map'))
                    output = {'seeker_outputs': [seeker_out], 'hider_outputs': [hider_out]}
                else:
                    output = self.model(images)

                loss_dict = self.loss_fn(output, targets, stage=stage)
                loss = loss_dict['total_loss']

            # Skip NaN / Inf losses to prevent weight corruption
            if not torch.isfinite(loss):
                nan_count += 1
                optimizer.zero_grad()
                if nan_count > 50:
                    print(f"WARNING: Too many NaN losses ({nan_count}), "
                          "something is fundamentally wrong.")
                continue

            # Backward pass
            optimizer.zero_grad()
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=10.0
            )

            # Skip update if gradients are NaN
            if not torch.isfinite(grad_norm):
                nan_count += 1
                self.scaler.update()
                continue

            self.scaler.step(optimizer)
            self.scaler.update()

            # Update statistics
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'nan': nan_count,
            })
        
        if num_batches == 0:
            return float('nan')
        return total_loss / num_batches
    
    @torch.no_grad()
    def _validate(self, val_loader, stage):
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            stage: Training stage
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        for batch in tqdm(val_loader, desc='Validating'):
            images = batch['images'].to(self.device)
            targets = {
                'bboxes': batch['bboxes'].to(self.device),
                'labels': batch['labels'].to(self.device),
                'num_boxes': batch['num_boxes'].to(self.device),
            }
            
            # Forward pass
            output = self.model(images)
            
            # Compute loss
            loss_dict = self.loss_fn(output, targets, stage=stage)
            total_loss += loss_dict['total_loss'].item()
            
            # Collect predictions and targets for mAP computation
            for i in range(len(output['boxes'])):
                all_predictions.append({
                    'boxes': output['boxes'][i].cpu(),
                    'conf': output['conf'][i].cpu(),
                    'labels': output['cls'][i].cpu(),
                })
                
                n = targets['num_boxes'][i].item()
                all_targets.append({
                    'boxes': targets['bboxes'][i, :n].cpu(),
                    'labels': targets['labels'][i, :n].cpu(),
                })
        
        # Compute metrics
        avg_loss = total_loss / len(val_loader)
        
        # Simple mAP approximation (proper implementation in evaluation module)
        mAP = self._compute_simple_map(all_predictions, all_targets)
        
        return {
            'loss': avg_loss,
            'mAP': mAP,
        }
    
    def _compute_simple_map(self, predictions, targets, iou_thresh=0.5):
        """
        Compute simplified mAP (proper implementation in evaluation module).
        """
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for pred, gt in zip(predictions, targets):
            pred_boxes = pred['boxes']
            pred_conf = pred['conf']
            gt_boxes = gt['boxes']
            
            if len(pred_boxes) == 0:
                total_fn += len(gt_boxes)
                continue
            
            if len(gt_boxes) == 0:
                total_fp += len(pred_boxes)
                continue
            
            # Match predictions to ground truth
            from torchvision.ops import box_iou
            ious = box_iou(pred_boxes, gt_boxes)
            
            matched_gt = set()
            for i in range(len(pred_boxes)):
                if pred_conf[i] < 0.25:
                    continue
                
                max_iou, max_idx = ious[i].max(dim=0)
                if max_iou >= iou_thresh and max_idx.item() not in matched_gt:
                    total_tp += 1
                    matched_gt.add(max_idx.item())
                else:
                    total_fp += 1
            
            total_fn += len(gt_boxes) - len(matched_gt)
        
        precision = total_tp / (total_tp + total_fp + 1e-7)
        recall = total_tp / (total_tp + total_fn + 1e-7)
        
        # Simplified AP approximation
        ap = precision * recall
        
        return ap
    
    def _configure_model_for_stage(self, stage):
        """
        Configure model parameters for training stage.
        
        Args:
            stage: 'seeker', 'hider', or 'joint'
        """
        if stage == 'seeker':
            # Train backbone + seeker, freeze hider
            self.model.unfreeze_backbone()
            self.model.unfreeze_seeker()
            self.model.freeze_hider()
        
        elif stage == 'hider':
            # Freeze backbone + seeker, train hider
            self.model.freeze_backbone()
            self.model.freeze_seeker()
            self.model.unfreeze_hider()
        
        else:  # joint
            # Train everything
            self.model.unfreeze_backbone()
            self.model.unfreeze_seeker()
            self.model.unfreeze_hider()
    
    def _create_optimizer(self, stage):
        """
        Create optimizer for training stage.
        
        Args:
            stage: 'seeker', 'hider', or 'joint'
        
        Returns:
            Optimizer
        """
        config = self.config.training.optimizer
        
        param_groups = self.model.get_trainable_params(stage)
        
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=tuple(config.betas)
        )
        
        return optimizer
    
    def _save_checkpoint(self, filename, metrics=None):
        """
        Save training checkpoint.
        
        Args:
            filename: Checkpoint filename
            metrics: Optional metrics to save
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config,
        }
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")
    
    def load_checkpoint(self, path):
        """
        Load training checkpoint.
        
        Args:
            path: Checkpoint path
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_metric = checkpoint.get('best_metric', 0.0)
        
        print(f"Loaded checkpoint from {path}")
        print(f"Epoch: {self.current_epoch}, Best metric: {self.best_metric:.4f}")
    
    def resume_training(self, checkpoint_path, train_loader, val_loader=None):
        """
        Resume training from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        self.load_checkpoint(checkpoint_path)
        
        # Determine which stage to resume
        config = self.config.training
        
        if self.current_epoch <= config.stage1_epochs:
            start_stage = 'seeker'
            start_epoch = self.current_epoch + 1
        elif self.current_epoch <= config.stage1_epochs + config.stage2_epochs:
            start_stage = 'hider'
            start_epoch = self.current_epoch + 1
        else:
            start_stage = 'joint'
            start_epoch = self.current_epoch + 1
        
        print(f"Resuming from stage: {start_stage}, epoch: {start_epoch}")
        
        # Continue training from current stage
        if start_stage == 'seeker':
            self._train_stage(train_loader, val_loader, 'seeker', 
                            start_epoch, config.stage1_epochs)
            self._train_stage(train_loader, val_loader, 'hider',
                            config.stage1_epochs + 1, 
                            config.stage1_epochs + config.stage2_epochs)
            self._train_stage(train_loader, val_loader, 'joint',
                            config.stage1_epochs + config.stage2_epochs + 1,
                            config.epochs)
        elif start_stage == 'hider':
            self._train_stage(train_loader, val_loader, 'hider',
                            start_epoch, config.stage1_epochs + config.stage2_epochs)
            self._train_stage(train_loader, val_loader, 'joint',
                            config.stage1_epochs + config.stage2_epochs + 1,
                            config.epochs)
        else:
            self._train_stage(train_loader, val_loader, 'joint',
                            start_epoch, config.epochs)
