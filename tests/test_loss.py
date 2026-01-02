"""Tests for loss functions."""

import pytest
import torch
import torch.nn as nn

from src.training.loss import (
    FocalLoss,
    get_loss_function,
    compute_loss
)


class TestFocalLoss:
    """Test Focal Loss implementation."""
    
    def test_focal_loss_init(self):
        """Test Focal Loss initialization."""
        loss_fn = FocalLoss(alpha=1.0, gamma=2.0)
        assert loss_fn.alpha == 1.0
        assert loss_fn.gamma == 2.0
        assert loss_fn.reduction == 'mean'
    
    def test_focal_loss_forward(self):
        """Test Focal Loss forward pass."""
        loss_fn = FocalLoss()
        inputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss = loss_fn(inputs, targets)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss.item() >= 0
    
    def test_focal_loss_reduction_none(self):
        """Test Focal Loss with no reduction."""
        loss_fn = FocalLoss(reduction='none')
        inputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss = loss_fn(inputs, targets)
        
        assert loss.shape == (8,)
    
    def test_focal_loss_reduction_sum(self):
        """Test Focal Loss with sum reduction."""
        loss_fn = FocalLoss(reduction='sum')
        inputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss = loss_fn(inputs, targets)
        
        assert loss.dim() == 0
        assert loss.item() >= 0
    
    def test_focal_loss_gradient_flow(self):
        """Test that gradients flow through Focal Loss."""
        loss_fn = FocalLoss()
        inputs = torch.randn(8, 10, requires_grad=True)
        targets = torch.randint(0, 10, (8,))
        
        loss = loss_fn(inputs, targets)
        loss.backward()
        
        assert inputs.grad is not None
        assert inputs.grad.shape == inputs.shape


class TestGetLossFunction:
    """Test loss function factory."""
    
    def test_get_cross_entropy(self):
        """Test getting CrossEntropyLoss."""
        loss_fn = get_loss_function(loss_type='cross_entropy')
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
    
    def test_get_focal_loss(self):
        """Test getting Focal Loss."""
        loss_fn = get_loss_function(loss_type='focal')
        assert isinstance(loss_fn, FocalLoss)
    
    def test_get_label_smoothing(self):
        """Test getting loss with label smoothing."""
        loss_fn = get_loss_function(loss_type='label_smoothing')
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
    
    def test_get_from_config(self):
        """Test getting loss from config."""
        config = {
            'training': {
                'loss': 'focal',
                'loss_params': {
                    'alpha': 0.25,
                    'gamma': 2.0
                }
            }
        }
        loss_fn = get_loss_function(config)
        assert isinstance(loss_fn, FocalLoss)
        assert loss_fn.alpha == 0.25
        assert loss_fn.gamma == 2.0
    
    def test_default_loss(self):
        """Test default loss function."""
        loss_fn = get_loss_function()
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
    
    def test_invalid_loss_type(self):
        """Test that invalid loss type raises error."""
        with pytest.raises(ValueError, match="Unknown loss type"):
            get_loss_function(loss_type='invalid')
    
    def test_cross_entropy_with_label_smoothing(self):
        """Test CrossEntropyLoss with label smoothing from config."""
        config = {
            'training': {
                'loss': 'cross_entropy',
                'loss_params': {
                    'label_smoothing': 0.1
                }
            }
        }
        loss_fn = get_loss_function(config)
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
        # Label smoothing is an attribute in PyTorch 1.10+
        if hasattr(loss_fn, 'label_smoothing'):
            assert loss_fn.label_smoothing == 0.1


class TestComputeLoss:
    """Test compute_loss utility function."""
    
    def test_compute_loss_mean(self):
        """Test loss computation with mean reduction."""
        loss_fn = nn.CrossEntropyLoss(reduction='none')
        outputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss = compute_loss(loss_fn, outputs, targets, reduction='mean')
        
        assert loss.dim() == 0
        assert loss.item() >= 0
    
    def test_compute_loss_sum(self):
        """Test loss computation with sum reduction."""
        loss_fn = nn.CrossEntropyLoss(reduction='none')
        outputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss = compute_loss(loss_fn, outputs, targets, reduction='sum')
        
        assert loss.dim() == 0
    
    def test_compute_loss_none(self):
        """Test loss computation with no reduction."""
        loss_fn = nn.CrossEntropyLoss(reduction='mean')
        outputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss = compute_loss(loss_fn, outputs, targets, reduction='none')
        
        assert loss.shape == (8,)
    
    def test_compute_loss_preserves_gradient(self):
        """Test that compute_loss preserves gradients."""
        loss_fn = nn.CrossEntropyLoss()
        outputs = torch.randn(8, 10, requires_grad=True)
        targets = torch.randint(0, 10, (8,))
        
        loss = compute_loss(loss_fn, outputs, targets)
        loss.backward()
        
        assert outputs.grad is not None


class TestLossIntegration:
    """Integration tests for loss functions."""
    
    def test_loss_with_model_output(self):
        """Test loss function with model output."""
        model = nn.Linear(128, 10)
        loss_fn = get_loss_function(loss_type='cross_entropy')
        
        x = torch.randn(16, 128)
        targets = torch.randint(0, 10, (16,))
        
        outputs = model(x)
        loss = loss_fn(outputs, targets)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0
        
        # Test backpropagation
        loss.backward()
        for param in model.parameters():
            assert param.grad is not None
    
    def test_different_loss_functions_same_interface(self):
        """Test that different loss functions have consistent interface."""
        outputs = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        
        loss_types = ['cross_entropy', 'focal', 'label_smoothing']
        
        for loss_type in loss_types:
            loss_fn = get_loss_function(loss_type=loss_type)
            loss = loss_fn(outputs, targets)
            
            assert isinstance(loss, torch.Tensor)
            assert loss.dim() == 0
            assert loss.item() >= 0
