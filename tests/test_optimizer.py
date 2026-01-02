"""Tests for optimizer and scheduler configuration."""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR

from src.training.optimizer import (
    get_optimizer,
    get_scheduler,
    get_optimizer_and_scheduler
)


class TestGetOptimizer:
    """Test optimizer factory function."""
    
    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        return nn.Linear(10, 5)
    
    def test_get_adam_optimizer(self, simple_model):
        """Test getting Adam optimizer."""
        optimizer = get_optimizer(simple_model, optimizer_type='adam', lr=0.001)
        assert isinstance(optimizer, optim.Adam)
        assert optimizer.param_groups[0]['lr'] == 0.001
    
    def test_get_adamw_optimizer(self, simple_model):
        """Test getting AdamW optimizer."""
        optimizer = get_optimizer(simple_model, optimizer_type='adamw', lr=0.001)
        assert isinstance(optimizer, optim.AdamW)
    
    def test_get_sgd_optimizer(self, simple_model):
        """Test getting SGD optimizer."""
        optimizer = get_optimizer(simple_model, optimizer_type='sgd', lr=0.01, momentum=0.9)
        assert isinstance(optimizer, optim.SGD)
        assert optimizer.param_groups[0]['momentum'] == 0.9
    
    def test_get_rmsprop_optimizer(self, simple_model):
        """Test getting RMSprop optimizer."""
        optimizer = get_optimizer(simple_model, optimizer_type='rmsprop', lr=0.001)
        assert isinstance(optimizer, optim.RMSprop)
    
    def test_get_optimizer_from_config(self, simple_model):
        """Test getting optimizer from config."""
        config = {
            'training': {
                'optimizer': 'adam',
                'learning_rate': 0.001,
                'optimizer_params': {
                    'weight_decay': 0.0001
                }
            }
        }
        optimizer = get_optimizer(simple_model, config)
        assert isinstance(optimizer, optim.Adam)
        assert optimizer.param_groups[0]['lr'] == 0.001
        assert optimizer.param_groups[0]['weight_decay'] == 0.0001
    
    def test_default_optimizer(self, simple_model):
        """Test default optimizer."""
        optimizer = get_optimizer(simple_model)
        assert isinstance(optimizer, optim.Adam)
    
    def test_invalid_optimizer_type(self, simple_model):
        """Test that invalid optimizer type raises error."""
        with pytest.raises(ValueError, match="Unknown optimizer type"):
            get_optimizer(simple_model, optimizer_type='invalid')
    
    def test_optimizer_updates_parameters(self, simple_model):
        """Test that optimizer can update model parameters."""
        optimizer = get_optimizer(simple_model, optimizer_type='adam', lr=0.01)
        
        # Get initial parameter values
        initial_params = [p.clone() for p in simple_model.parameters()]
        
        # Forward pass and backward
        x = torch.randn(4, 10)
        y = torch.randn(4, 5)
        output = simple_model(x)
        loss = nn.MSELoss()(output, y)
        loss.backward()
        
        # Optimizer step
        optimizer.step()
        
        # Check parameters changed
        for initial, current in zip(initial_params, simple_model.parameters()):
            assert not torch.equal(initial, current)


class TestGetScheduler:
    """Test scheduler factory function."""
    
    @pytest.fixture
    def optimizer(self):
        """Create optimizer for testing."""
        model = nn.Linear(10, 5)
        return optim.Adam(model.parameters(), lr=0.01)
    
    def test_get_step_scheduler(self, optimizer):
        """Test getting StepLR scheduler."""
        scheduler = get_scheduler(optimizer, scheduler_type='step', step_size=10, gamma=0.1)
        assert isinstance(scheduler, StepLR)
    
    def test_get_plateau_scheduler(self, optimizer):
        """Test getting ReduceLROnPlateau scheduler."""
        scheduler = get_scheduler(optimizer, scheduler_type='plateau', patience=5)
        assert isinstance(scheduler, ReduceLROnPlateau)
    
    def test_get_cosine_scheduler(self, optimizer):
        """Test getting CosineAnnealingLR scheduler."""
        scheduler = get_scheduler(optimizer, scheduler_type='cosine', T_max=50)
        assert isinstance(scheduler, CosineAnnealingLR)
    
    def test_get_scheduler_from_config(self, optimizer):
        """Test getting scheduler from config."""
        config = {
            'training': {
                'scheduler': 'step',
                'scheduler_params': {
                    'step_size': 10,
                    'gamma': 0.5
                }
            }
        }
        scheduler = get_scheduler(optimizer, config)
        assert isinstance(scheduler, StepLR)
    
    def test_no_scheduler(self, optimizer):
        """Test getting no scheduler."""
        scheduler = get_scheduler(optimizer, scheduler_type='none')
        assert scheduler is None
    
    def test_invalid_scheduler_type(self, optimizer):
        """Test that invalid scheduler type raises error."""
        with pytest.raises(ValueError, match="Unknown scheduler type"):
            get_scheduler(optimizer, scheduler_type='invalid')
    
    def test_step_scheduler_updates_lr(self, optimizer):
        """Test that StepLR scheduler updates learning rate."""
        initial_lr = optimizer.param_groups[0]['lr']
        scheduler = get_scheduler(optimizer, scheduler_type='step', step_size=1, gamma=0.5)
        
        # Step scheduler
        scheduler.step()
        
        new_lr = optimizer.param_groups[0]['lr']
        assert new_lr == initial_lr * 0.5
    
    def test_plateau_scheduler_updates_lr(self, optimizer):
        """Test that ReduceLROnPlateau scheduler updates learning rate."""
        initial_lr = optimizer.param_groups[0]['lr']
        scheduler = get_scheduler(
            optimizer, 
            scheduler_type='plateau', 
            patience=2, 
            factor=0.5
        )
        
        # Simulate plateauing metric - need patience+1 steps
        for _ in range(4):  # patience=2, so need 3+ steps to trigger
            scheduler.step(0.5)  # Same metric value
        
        new_lr = optimizer.param_groups[0]['lr']
        assert new_lr < initial_lr


class TestGetOptimizerAndScheduler:
    """Test combined optimizer and scheduler setup."""
    
    def test_get_optimizer_and_scheduler_from_config(self):
        """Test getting both optimizer and scheduler from config."""
        model = nn.Linear(10, 5)
        config = {
            'training': {
                'optimizer': 'adam',
                'learning_rate': 0.001,
                'scheduler': 'step',
                'scheduler_params': {
                    'step_size': 10,
                    'gamma': 0.1
                }
            }
        }
        
        optimizer, scheduler = get_optimizer_and_scheduler(model, config)
        
        assert isinstance(optimizer, optim.Adam)
        assert isinstance(scheduler, StepLR)
        assert optimizer.param_groups[0]['lr'] == 0.001
    
    def test_get_optimizer_without_scheduler(self):
        """Test getting optimizer without scheduler."""
        model = nn.Linear(10, 5)
        config = {
            'training': {
                'optimizer': 'sgd',
                'learning_rate': 0.01,
                'scheduler': 'none'
            }
        }
        
        optimizer, scheduler = get_optimizer_and_scheduler(model, config)
        
        assert isinstance(optimizer, optim.SGD)
        assert scheduler is None


class TestOptimizerIntegration:
    """Integration tests for optimizer and scheduler."""
    
    def test_training_loop_with_optimizer_and_scheduler(self):
        """Test optimizer and scheduler in a simple training loop."""
        model = nn.Linear(10, 5)
        config = {
            'training': {
                'optimizer': 'adam',
                'learning_rate': 0.01,
                'scheduler': 'step',
                'scheduler_params': {
                    'step_size': 2,
                    'gamma': 0.5
                }
            }
        }
        
        optimizer, scheduler = get_optimizer_and_scheduler(model, config)
        initial_lr = optimizer.param_groups[0]['lr']
        
        # Simulate training for a few steps
        for epoch in range(5):
            # Forward pass
            x = torch.randn(4, 10)
            y = torch.randn(4, 5)
            output = model(x)
            loss = nn.MSELoss()(output, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Scheduler step
            scheduler.step()
            
            # Check LR changed after step_size epochs
            current_lr = optimizer.param_groups[0]['lr']
            if epoch >= 2:
                assert current_lr < initial_lr
    
    def test_different_optimizer_scheduler_combinations(self):
        """Test various optimizer and scheduler combinations."""
        model = nn.Linear(10, 5)
        
        combinations = [
            ('adam', 'step'),
            ('adamw', 'cosine'),
            ('sgd', 'plateau'),
            ('rmsprop', 'none')
        ]
        
        for opt_type, sched_type in combinations:
            config = {
                'training': {
                    'optimizer': opt_type,
                    'learning_rate': 0.001,
                    'scheduler': sched_type
                }
            }
            
            optimizer, scheduler = get_optimizer_and_scheduler(model, config)
            assert optimizer is not None
            
            # Check scheduler type
            if sched_type == 'none':
                assert scheduler is None
            else:
                assert scheduler is not None
