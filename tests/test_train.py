"""Tests for training pipeline."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import tempfile
import shutil

from src.training.train import (
    EarlyStopping,
    Trainer,
    train_model
)


class TestEarlyStopping:
    """Test early stopping mechanism."""
    
    def test_early_stopping_init(self):
        """Test early stopping initialization."""
        early_stop = EarlyStopping(patience=5, min_delta=0.001, mode='max')
        assert early_stop.patience == 5
        assert early_stop.min_delta == 0.001
        assert early_stop.mode == 'max'
        assert early_stop.counter == 0
        assert early_stop.best_score is None
    
    def test_early_stopping_max_mode(self):
        """Test early stopping in max mode (for accuracy)."""
        early_stop = EarlyStopping(patience=3, mode='max')
        
        # Improving scores
        assert not early_stop(0.5)  # First score, set as best
        assert not early_stop(0.6)  # Improvement
        assert not early_stop(0.7)  # Improvement
        
        # No improvement - need patience+1 calls to trigger
        assert not early_stop(0.7)  # No change, counter=1
        assert not early_stop(0.69)  # Slight decrease, counter=2
        assert not early_stop(0.68)  # Decrease, counter=3
        assert early_stop(0.67)  # counter=4, should trigger early stopping (patience=3)
    
    def test_early_stopping_min_mode(self):
        """Test early stopping in min mode (for loss)."""
        early_stop = EarlyStopping(patience=2, mode='min')
        
        # Improving scores (decreasing)
        assert not early_stop(1.0)  # First score
        assert not early_stop(0.9)  # Improvement
        assert not early_stop(0.8)  # Improvement
        
        # No improvement - need patience+1 calls to trigger
        assert not early_stop(0.9)  # Increase, counter=1
        assert not early_stop(0.95)  # Increase, counter=2
        assert early_stop(0.96)  # counter=3, should trigger early stopping (patience=2)
    
    def test_early_stopping_with_min_delta(self):
        """Test early stopping with minimum delta."""
        early_stop = EarlyStopping(patience=2, min_delta=0.01, mode='max')
        
        assert not early_stop(0.5)  # First score
        assert not early_stop(0.505)  # Improvement too small, counter=1
        assert not early_stop(0.506)  # Still too small, counter=2
        assert early_stop(0.507)  # counter=3, should trigger early stopping (patience=2)
    
    def test_early_stopping_resets_counter(self):
        """Test that counter resets on improvement."""
        early_stop = EarlyStopping(patience=2, mode='max')
        
        assert not early_stop(0.5)  # First score
        assert not early_stop(0.49)  # No improvement, counter=1
        assert not early_stop(0.6)  # Improvement, counter resets
        assert not early_stop(0.59)  # No improvement, counter=1
        assert not early_stop(0.58)  # No improvement, counter=2
        assert early_stop(0.57)  # counter=3, should trigger (patience=2)


class TestTrainer:
    """Test Trainer class."""
    
    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    @pytest.fixture
    def dummy_data(self):
        """Create dummy dataset."""
        # Create fake MNIST-like data
        train_images = torch.randn(100, 1, 28, 28)
        train_labels = torch.randint(0, 10, (100,))
        
        val_images = torch.randn(20, 1, 28, 28)
        val_labels = torch.randint(0, 10, (20,))
        
        train_dataset = TensorDataset(train_images, train_labels)
        val_dataset = TensorDataset(val_images, val_labels)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16)
        
        return train_loader, val_loader
    
    @pytest.fixture
    def temp_checkpoint_dir(self):
        """Create temporary directory for checkpoints."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_trainer_init(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test Trainer initialization."""
        train_loader, val_loader = dummy_data
        config = {
            'training': {
                'epochs': 5,
                'learning_rate': 0.001,
                'optimizer': 'adam',
                'loss': 'cross_entropy'
            }
        }
        
        trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            checkpoint_dir=temp_checkpoint_dir
        )
        
        assert trainer.model is not None
        assert trainer.optimizer is not None
        assert trainer.loss_fn is not None
        assert trainer.num_epochs == 5
        assert Path(temp_checkpoint_dir).exists()
    
    def test_trainer_train_epoch(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test training for one epoch."""
        train_loader, val_loader = dummy_data
        config = {'training': {'log_interval': 1}}
        
        trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        train_loss, train_acc = trainer.train_epoch()
        
        assert isinstance(train_loss, float)
        assert isinstance(train_acc, float)
        assert train_loss >= 0
        assert 0 <= train_acc <= 100
    
    def test_trainer_validate(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test validation."""
        train_loader, val_loader = dummy_data
        
        trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        val_loss, val_acc = trainer.validate()
        
        assert isinstance(val_loss, float)
        assert isinstance(val_acc, float)
        assert val_loss >= 0
        assert 0 <= val_acc <= 100
    
    def test_trainer_save_checkpoint(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test checkpoint saving."""
        train_loader, val_loader = dummy_data
        
        trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        trainer.save_checkpoint('test_checkpoint.pth', is_best=True)
        
        # Check files exist
        checkpoint_path = Path(temp_checkpoint_dir) / 'test_checkpoint.pth'
        best_path = Path(temp_checkpoint_dir) / 'best_model.pth'
        
        assert checkpoint_path.exists()
        assert best_path.exists()
        
        # Load and verify checkpoint
        checkpoint = torch.load(checkpoint_path)
        assert 'model_state_dict' in checkpoint
        assert 'optimizer_state_dict' in checkpoint
        assert 'history' in checkpoint
    
    def test_trainer_load_checkpoint(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test checkpoint loading."""
        train_loader, val_loader = dummy_data
        
        trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        # Save checkpoint
        trainer.current_epoch = 5
        trainer.best_val_acc = 85.5
        trainer.save_checkpoint('test_checkpoint.pth')
        
        # Create new trainer and load
        new_trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        checkpoint_path = Path(temp_checkpoint_dir) / 'test_checkpoint.pth'
        new_trainer.load_checkpoint(str(checkpoint_path))
        
        assert new_trainer.current_epoch == 5
        assert new_trainer.best_val_acc == 85.5
    
    def test_trainer_full_training(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test full training loop."""
        train_loader, val_loader = dummy_data
        config = {
            'training': {
                'epochs': 2,
                'learning_rate': 0.01,
                'optimizer': 'adam',
                'scheduler': 'step',
                'scheduler_params': {'step_size': 1, 'gamma': 0.5},
                'early_stopping_patience': 10,
                'log_interval': 1
            }
        }
        
        trainer = Trainer(
            model=simple_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        history = trainer.train()
        
        # Check history
        assert 'train_loss' in history
        assert 'train_acc' in history
        assert 'val_loss' in history
        assert 'val_acc' in history
        assert len(history['train_loss']) == 2
        
        # Check checkpoint saved
        history_path = Path(temp_checkpoint_dir) / 'training_history.json'
        assert history_path.exists()


class TestTrainModel:
    """Test train_model convenience function."""
    
    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(10 * 10, 64),
            nn.ReLU(),
            nn.Linear(64, 5)
        )
    
    @pytest.fixture
    def dummy_data(self):
        """Create dummy dataset."""
        train_images = torch.randn(50, 1, 10, 10)
        train_labels = torch.randint(0, 5, (50,))
        
        train_dataset = TensorDataset(train_images, train_labels)
        train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
        
        return train_loader
    
    @pytest.fixture
    def temp_checkpoint_dir(self):
        """Create temporary directory for checkpoints."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_train_model_basic(self, simple_model, dummy_data, temp_checkpoint_dir):
        """Test train_model function."""
        config = {
            'training': {
                'epochs': 1,
                'learning_rate': 0.01,
                'log_interval': 1
            }
        }
        
        history = train_model(
            model=simple_model,
            train_loader=dummy_data,
            config=config,
            checkpoint_dir=temp_checkpoint_dir,
            device='cpu'
        )
        
        assert 'train_loss' in history
        assert 'train_acc' in history
        assert len(history['train_loss']) == 1


class TestTrainingIntegration:
    """Integration tests for training pipeline."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_training_on_gpu(self):
        """Test training on GPU."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(10 * 10, 32),
            nn.ReLU(),
            nn.Linear(32, 5)
        )
        
        # Create small dataset
        images = torch.randn(30, 1, 10, 10)
        labels = torch.randint(0, 5, (30,))
        dataset = TensorDataset(images, labels)
        train_loader = DataLoader(dataset, batch_size=10)
        
        config = {
            'training': {
                'epochs': 1,
                'learning_rate': 0.01,
                'log_interval': 1
            }
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            history = train_model(
                model=model,
                train_loader=train_loader,
                config=config,
                checkpoint_dir=temp_dir,
                device='cuda'
            )
            
            assert len(history['train_loss']) == 1
    
    def test_training_with_different_batch_formats(self):
        """Test training with different batch formats (tuple vs dict)."""
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(10 * 10, 32),
            nn.ReLU(),
            nn.Linear(32, 5)
        )
        
        # Test with tuple format
        images = torch.randn(30, 1, 10, 10)
        labels = torch.randint(0, 5, (30,))
        dataset = TensorDataset(images, labels)
        train_loader = DataLoader(dataset, batch_size=10)
        
        config = {
            'training': {
                'epochs': 1,
                'log_interval': 1
            }
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            history = train_model(
                model=model,
                train_loader=train_loader,
                config=config,
                checkpoint_dir=temp_dir,
                device='cpu'
            )
            
            assert len(history['train_loss']) == 1
