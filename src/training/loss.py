"""
Loss functions for face recognition training.

This module provides various loss functions commonly used in face recognition,
including CrossEntropyLoss, and support for future additions like Center Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focal Loss applies a modulating term to the cross entropy loss
    to focus on hard, misclassified examples.
    
    Reference: https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for class balance.
            gamma: Focusing parameter for modulating loss.
            reduction: Specifies the reduction to apply to the output:
                      'none' | 'mean' | 'sum'.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predictions of shape (batch_size, num_classes).
            targets: Ground truth labels of shape (batch_size,).
        
        Returns:
            Scalar loss value.
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'none':
            return focal_loss
        elif self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            raise ValueError(f"Invalid reduction mode: {self.reduction}")


def get_loss_function(config: Optional[Dict[str, Any]] = None, 
                      loss_type: Optional[str] = None) -> nn.Module:
    """
    Get loss function based on configuration or type string.
    
    Args:
        config: Configuration dictionary containing loss settings.
        loss_type: Explicit loss type override. Options:
                  - 'cross_entropy': Standard cross-entropy loss
                  - 'focal': Focal loss for class imbalance
                  - 'label_smoothing': Cross-entropy with label smoothing
    
    Returns:
        PyTorch loss function module.
    
    Raises:
        ValueError: If loss type is not recognized.
    
    Examples:
        >>> # Using config
        >>> config = {'training': {'loss': 'cross_entropy'}}
        >>> loss_fn = get_loss_function(config)
        
        >>> # Using explicit type
        >>> loss_fn = get_loss_function(loss_type='focal')
    """
    # Determine loss type
    if loss_type is None and config is not None:
        loss_type = config.get('training', {}).get('loss', 'cross_entropy')
    elif loss_type is None:
        loss_type = 'cross_entropy'
    
    loss_type = loss_type.lower()
    
    # Get loss parameters from config
    loss_params = {}
    if config is not None:
        loss_params = config.get('training', {}).get('loss_params', {})
    
    # Create loss function
    if loss_type == 'cross_entropy':
        # Standard cross-entropy loss
        weight = loss_params.get('class_weights', None)
        if weight is not None and not isinstance(weight, torch.Tensor):
            weight = torch.tensor(weight, dtype=torch.float32)
        
        label_smoothing = loss_params.get('label_smoothing', 0.0)
        
        return nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing
        )
    
    elif loss_type == 'focal':
        # Focal loss for class imbalance
        alpha = loss_params.get('alpha', 1.0)
        gamma = loss_params.get('gamma', 2.0)
        return FocalLoss(alpha=alpha, gamma=gamma)
    
    elif loss_type == 'label_smoothing':
        # Cross-entropy with label smoothing
        smoothing = loss_params.get('smoothing', 0.1)
        return nn.CrossEntropyLoss(label_smoothing=smoothing)
    
    else:
        raise ValueError(
            f"Unknown loss type: {loss_type}. "
            f"Supported types: cross_entropy, focal, label_smoothing"
        )


def compute_loss(loss_fn: nn.Module,
                 outputs: torch.Tensor,
                 targets: torch.Tensor,
                 reduction: str = 'mean') -> torch.Tensor:
    """
    Compute loss with optional custom reduction.
    
    Args:
        loss_fn: Loss function module.
        outputs: Model predictions of shape (batch_size, num_classes).
        targets: Ground truth labels of shape (batch_size,).
        reduction: Reduction method ('mean', 'sum', 'none').
    
    Returns:
        Loss value (scalar if reduction is 'mean' or 'sum').
    
    Examples:
        >>> loss_fn = nn.CrossEntropyLoss(reduction='none')
        >>> outputs = torch.randn(32, 10)
        >>> targets = torch.randint(0, 10, (32,))
        >>> loss = compute_loss(loss_fn, outputs, targets, reduction='mean')
    """
    if hasattr(loss_fn, 'reduction'):
        # Save original reduction
        original_reduction = loss_fn.reduction
        loss_fn.reduction = reduction
        loss = loss_fn(outputs, targets)
        # Restore original reduction
        loss_fn.reduction = original_reduction
    else:
        loss = loss_fn(outputs, targets)
        
        # Apply custom reduction if needed
        if reduction == 'mean' and loss.dim() > 0:
            loss = loss.mean()
        elif reduction == 'sum' and loss.dim() > 0:
            loss = loss.sum()
    
    return loss
