"""
Training pipeline for face recognition model.

This module provides the main training loop with support for:
- GPU/CPU training with automatic device selection
- Model checkpointing (best and last)
- Early stopping
- Learning rate scheduling
- Training/validation monitoring
- TensorBoard logging (optional)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Callable
from tqdm import tqdm
import time
import json

from src.utils.device import get_device, move_to_device
from src.training.loss import get_loss_function
from src.training.optimizer import get_optimizer_and_scheduler
from src.utils.mlflow_logger import MLflowLogger


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max'):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping.
            min_delta: Minimum change to qualify as improvement.
            mode: 'max' for metrics to maximize (accuracy), 'min' for loss.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current metric value.
        
        Returns:
            True if should stop, False otherwise.
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter > self.patience:
                self.early_stop = True
                return True
        
        return False


class Trainer:
    """
    Main trainer class for face recognition model.
    
    Handles training loop, validation, checkpointing, and logging.
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 config: Optional[Dict[str, Any]] = None,
                 checkpoint_dir: str = 'models/checkpoints',
                 device: Optional[str] = None,
                 use_mlflow: bool = False,
                 mlflow_experiment: str = 'face_recognition'):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model to train.
            train_loader: Training data loader.
            val_loader: Validation data loader (optional).
            config: Training configuration dictionary.
            checkpoint_dir: Directory to save checkpoints.
            device: Device to use (None for auto-detect).
            use_mlflow: Whether to use MLflow for experiment tracking.
            mlflow_experiment: Name of MLflow experiment.
        """
        self.config = config or {}
        self.training_config = self.config.get('training', {})
        
        # Device setup
        self.device = get_device(device)
        print(f"Training on device: {self.device}")
        
        # Model
        self.model = move_to_device(model, self.device)
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Training components
        self.loss_fn = get_loss_function(self.config)
        self.optimizer, self.scheduler = get_optimizer_and_scheduler(self.model, self.config)
        
        # Training parameters
        self.num_epochs = self.training_config.get('epochs', 100)
        self.log_interval = self.training_config.get('log_interval', 10)
        
        # Early stopping
        patience = self.training_config.get('early_stopping_patience', 10)
        self.early_stopping = EarlyStopping(patience=patience, mode='max')
        
        # Checkpointing
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # MLflow logging
        self.use_mlflow = use_mlflow
        self.mlflow_logger = None
        if self.use_mlflow:
            self.mlflow_logger = MLflowLogger(experiment_name=mlflow_experiment)
        self.save_best_only = self.training_config.get('save_best_only', False)
        
        # Metrics tracking
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        self.best_val_acc = 0.0
        self.current_epoch = 0
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy).
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}/{self.num_epochs} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            if isinstance(batch, (list, tuple)):
                images, labels = batch
                images = move_to_device(images, self.device)
                labels = move_to_device(labels, self.device)
            elif isinstance(batch, dict):
                batch = move_to_device(batch, self.device)
                images = batch['image']
                labels = batch['label']
            else:
                raise ValueError("Batch must be tuple/list of (images, labels) or dict")
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.loss_fn(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            if (batch_idx + 1) % self.log_interval == 0:
                avg_loss = total_loss / (batch_idx + 1)
                accuracy = 100.0 * correct / total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{accuracy:.2f}%'
                })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self) -> Tuple[float, float]:
        """
        Validate the model.
        
        Returns:
            Tuple of (average_loss, accuracy).
        """
        if self.val_loader is None:
            return 0.0, 0.0
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {self.current_epoch + 1}/{self.num_epochs} [Val]')
            
            for batch in pbar:
                # Move batch to device
                if isinstance(batch, (list, tuple)):
                    images, labels = batch
                    images = move_to_device(images, self.device)
                    labels = move_to_device(labels, self.device)
                elif isinstance(batch, dict):
                    batch = move_to_device(batch, self.device)
                    images = batch['image']
                    labels = batch['label']
                else:
                    raise ValueError("Batch must be tuple/list of (images, labels) or dict")
                
                # Forward pass
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                
                # Statistics
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Update progress bar
                avg_loss = total_loss / (pbar.n + 1)
                accuracy = 100.0 * correct / total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{accuracy:.2f}%'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, filename: str, is_best: bool = False, **extra_info):
        """
        Save model checkpoint.
        
        Args:
            filename: Checkpoint filename.
            is_best: Whether this is the best model so far.
            **extra_info: Additional information to save.
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': self.config,
            **extra_info
        }
        
        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved: {filepath}")
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"Best model saved: {best_path}")
    
    def load_checkpoint(self, filepath: str) -> Dict[str, Any]:
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint file.
        
        Returns:
            Checkpoint dictionary.
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.history = checkpoint.get('history', self.history)
        
        print(f"Checkpoint loaded: {filepath}")
        print(f"Resuming from epoch {self.current_epoch + 1}")
        
        return checkpoint
    
    def train(self, resume_from: Optional[str] = None, run_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Main training loop.
        
        Args:
            resume_from: Path to checkpoint to resume from (optional).
            run_name: Name for MLflow run (optional).
        
        Returns:
            Training history dictionary.
        """
        # Resume from checkpoint if provided
        if resume_from:
            self.load_checkpoint(resume_from)
        
        # Start MLflow run
        if self.use_mlflow and self.mlflow_logger:
            self.mlflow_logger.start_run(run_name=run_name)
            # Log configuration
            self.mlflow_logger.log_config(self.config)
            # Log system info
            self.mlflow_logger.set_tag('device', str(self.device))
        
        print(f"\nStarting training for {self.num_epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Optimizer: {self.optimizer.__class__.__name__}")
        print(f"Scheduler: {self.scheduler.__class__.__name__ if self.scheduler else 'None'}")
        print(f"Loss function: {self.loss_fn.__class__.__name__}")
        if self.use_mlflow:
            print(f"MLflow run ID: {self.mlflow_logger.get_run_id()}")
        print()
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Training
            train_loss, train_acc = self.train_epoch()
            
            # Validation
            val_loss, val_acc = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)
            
            # Learning rate scheduling
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_acc if self.val_loader else train_loss)
                else:
                    self.scheduler.step()
            
            # Print epoch summary
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/{self.num_epochs} - {epoch_time:.2f}s")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            if self.val_loader:
                print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"  Learning Rate: {current_lr:.6f}")
            
            # Log metrics to MLflow
            if self.use_mlflow and self.mlflow_logger:
                metrics = {
                    'train_loss': train_loss,
                    'train_acc': train_acc,
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'learning_rate': current_lr
                }
                self.mlflow_logger.log_metrics(metrics, step=epoch)
            
            # Save checkpoint
            is_best = val_acc > self.best_val_acc if self.val_loader else train_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc if self.val_loader else train_acc
            
            if not self.save_best_only or is_best:
                self.save_checkpoint(
                    f'checkpoint_epoch_{epoch + 1}.pth',
                    is_best=is_best,
                    train_loss=train_loss,
                    train_acc=train_acc,
                    val_loss=val_loss,
                    val_acc=val_acc
                )
            
            # Early stopping
            metric_for_stopping = val_acc if self.val_loader else train_acc
            if self.early_stopping(metric_for_stopping):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
            
            print()
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        
        # Save final history
        history_path = self.checkpoint_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved: {history_path}")
        
        # Log artifacts to MLflow
        if self.use_mlflow and self.mlflow_logger:
            # Log training history
            self.mlflow_logger.log_artifact(str(history_path), artifact_path='history')
            # Log best model checkpoint
            best_checkpoint = self.checkpoint_dir / 'best_model.pth'
            if best_checkpoint.exists():
                self.mlflow_logger.log_checkpoint(str(best_checkpoint))
            # Log final metrics
            self.mlflow_logger.log_metrics({
                'final_best_val_acc': self.best_val_acc,
                'total_training_time_minutes': total_time / 60
            })
            # End MLflow run
            self.mlflow_logger.end_run()
            print(f"MLflow run completed")
        
        return self.history


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: Optional[DataLoader] = None,
                config: Optional[Dict[str, Any]] = None,
                checkpoint_dir: str = 'models/checkpoints',
                resume_from: Optional[str] = None,
                device: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to train a model.
    
    Args:
        model: PyTorch model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader (optional).
        config: Training configuration dictionary.
        checkpoint_dir: Directory to save checkpoints.
        resume_from: Path to checkpoint to resume from (optional).
        device: Device to use (None for auto-detect).
    
    Returns:
        Training history dictionary.
    
    Examples:
        >>> config = {...}
        >>> history = train_model(model, train_loader, val_loader, config)
    """
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        checkpoint_dir=checkpoint_dir,
        device=device
    )
    
    return trainer.train(resume_from=resume_from)
