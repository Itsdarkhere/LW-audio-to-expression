"""
Training loop and utilities
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Dict, Optional
import yaml
import time

from .losses import DistillationLoss

logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer class for audio-to-blendshape model
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: torch.device,
        checkpoint_dir: str = "models/checkpoints",
        log_dir: str = "logs",
    ):
        """
        Initialize trainer

        Args:
            model: The model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Configuration dictionary
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for tensorboard logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        # Setup directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Training config
        train_cfg = config['training']
        self.num_epochs = train_cfg['num_epochs']
        self.gradient_clip = train_cfg['gradient_clip']

        # Loss function
        self.criterion = DistillationLoss(
            mse_weight=train_cfg['mse_weight'],
            velocity_weight=train_cfg['velocity_weight'],
            magnitude_weight=train_cfg.get('magnitude_weight', 0.5),
            under_penalty=train_cfg.get('under_penalty', 5.0),
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=train_cfg['learning_rate'],
            weight_decay=train_cfg['weight_decay'],
        )

        # Learning rate scheduler
        scheduler_cfg = train_cfg['scheduler']
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=scheduler_cfg['mode'],
            factor=scheduler_cfg['factor'],
            patience=scheduler_cfg['patience'],
            min_lr=scheduler_cfg['min_lr'],
        )

        # Tensorboard
        if config['experiment']['tensorboard']:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        else:
            self.writer = None

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.global_step = 0

        # Early stopping
        self.early_stopping_patience = train_cfg['early_stopping']['patience']
        self.early_stopping_counter = 0
        self.early_stopping_min_delta = train_cfg['early_stopping']['min_delta']

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0
        total_mse = 0
        total_velocity = 0
        total_magnitude = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(pbar):
            # Move to device (ensure float32 for MPS compatibility)
            audio = batch['audio'].float().to(self.device)
            blendshapes = batch['blendshapes'].float().to(self.device)
            lengths = batch['lengths'].to(self.device)

            # Create mask for variable lengths
            max_len = audio.size(1)
            mask = torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]

            # Forward pass (pass None for hidden_state during training)
            pred, _ = self.model(audio, hidden_state=None, lengths=lengths)

            # Compute loss
            loss_dict = self.criterion(pred, blendshapes, mask)
            loss = loss_dict['loss']

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.gradient_clip
                )

            self.optimizer.step()

            # Accumulate metrics
            total_loss += loss.item()
            total_mse += loss_dict['mse_loss']
            total_velocity += loss_dict['velocity_loss']
            total_magnitude += loss_dict['magnitude_loss']

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })

            # Log to tensorboard
            if self.writer and self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/mse', loss_dict['mse_loss'], self.global_step)
                self.writer.add_scalar(
                    'train/velocity',
                    loss_dict['velocity_loss'],
                    self.global_step
                )
                self.writer.add_scalar(
                    'train/magnitude',
                    loss_dict['magnitude_loss'],
                    self.global_step
                )
                self.writer.add_scalar(
                    'train/lr',
                    self.optimizer.param_groups[0]['lr'],
                    self.global_step
                )

            self.global_step += 1

        # Epoch metrics
        num_batches = len(self.train_loader)
        return {
            'loss': total_loss / num_batches,
            'mse_loss': total_mse / num_batches,
            'velocity_loss': total_velocity / num_batches,
            'magnitude_loss': total_magnitude / num_batches,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0
        total_mse = 0
        total_velocity = 0
        total_magnitude = 0

        for batch in tqdm(self.val_loader, desc="Validation"):
            # Move to device (ensure float32 for MPS compatibility)
            audio = batch['audio'].float().to(self.device)
            blendshapes = batch['blendshapes'].float().to(self.device)
            lengths = batch['lengths'].to(self.device)

            # Create mask
            max_len = audio.size(1)
            mask = torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]

            # Forward pass (pass None for hidden_state during training)
            pred, _ = self.model(audio, hidden_state=None, lengths=lengths)

            # Compute loss
            loss_dict = self.criterion(pred, blendshapes, mask)

            total_loss += loss_dict['loss'].item()
            total_mse += loss_dict['mse_loss']
            total_velocity += loss_dict['velocity_loss']
            total_magnitude += loss_dict['magnitude_loss']

        num_batches = len(self.val_loader)
        return {
            'loss': total_loss / num_batches,
            'mse_loss': total_mse / num_batches,
            'velocity_loss': total_velocity / num_batches,
            'magnitude_loss': total_magnitude / num_batches,
        }

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
        }

        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint: {filepath}")

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")

    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")

    def train(self):
        """
        Main training loop
        """
        logger.info("Starting training...")
        logger.info(f"Model parameters: {self.model.count_parameters():,}")

        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch
            start_time = time.time()

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Learning rate scheduling
            self.scheduler.step(val_metrics['loss'])

            # Logging
            epoch_time = time.time() - start_time
            logger.info(
                f"Epoch {epoch}: "
                f"Train Loss={train_metrics['loss']:.6f}, "
                f"Val Loss={val_metrics['loss']:.6f}, "
                f"Time={epoch_time:.1f}s"
            )

            # Tensorboard
            if self.writer:
                self.writer.add_scalar('epoch/train_loss', train_metrics['loss'], epoch)
                self.writer.add_scalar('epoch/val_loss', val_metrics['loss'], epoch)
                self.writer.add_scalar('epoch/learning_rate',
                                     self.optimizer.param_groups[0]['lr'], epoch)

            # Save checkpoint
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
                self.early_stopping_counter = 0
            else:
                self.early_stopping_counter += 1

            self.save_checkpoint(f"checkpoint_epoch_{epoch}.pth", is_best=is_best)

            # Early stopping
            if self.early_stopping_counter >= self.early_stopping_patience:
                logger.info(
                    f"Early stopping triggered after {epoch + 1} epochs. "
                    f"Best val loss: {self.best_val_loss:.6f}"
                )
                break

        logger.info("Training completed!")
        logger.info(f"Best validation loss: {self.best_val_loss:.6f}")

        if self.writer:
            self.writer.close()


if __name__ == "__main__":
    print("Trainer module - use train.py to run training")
