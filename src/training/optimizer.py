"""
Optimizer and learning rate scheduler configuration.

This module provides utilities for creating optimizers and learning rate
schedulers based on configuration settings.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    StepLR,
    ReduceLROnPlateau,
    CosineAnnealingLR,
    ExponentialLR,
    MultiStepLR
)
from typing import Dict, Any, Optional, Tuple


def get_optimizer(model: nn.Module,
                  config: Optional[Dict[str, Any]] = None,
                  optimizer_type: Optional[str] = None,
                  lr: Optional[float] = None,
                  **kwargs) -> optim.Optimizer:
    """
    Create optimizer based on configuration.
    
    Args:
        model: PyTorch model to optimize.
        config: Configuration dictionary containing optimizer settings.
        optimizer_type: Explicit optimizer type override. Options:
                       - 'adam': Adam optimizer
                       - 'adamw': AdamW optimizer with weight decay
                       - 'sgd': SGD with momentum
                       - 'rmsprop': RMSprop optimizer
        lr: Learning rate override.
        **kwargs: Additional optimizer-specific parameters.
    
    Returns:
        Configured optimizer.
    
    Raises:
        ValueError: If optimizer type is not recognized.
    
    Examples:
        >>> config = {'training': {'optimizer': 'adam', 'learning_rate': 0.001}}
        >>> optimizer = get_optimizer(model, config)
        
        >>> # Explicit parameters
        >>> optimizer = get_optimizer(model, optimizer_type='sgd', lr=0.01, momentum=0.9)
    """
    # Extract config parameters
    if config is not None:
        training_config = config.get('training', {})
        optimizer_type = optimizer_type or training_config.get('optimizer', 'adam')
        lr = lr or training_config.get('learning_rate', 0.001)
        optimizer_params = training_config.get('optimizer_params', {})
    else:
        optimizer_type = optimizer_type or 'adam'
        lr = lr or 0.001
        optimizer_params = {}
    
    # Merge kwargs with optimizer_params (kwargs take precedence)
    optimizer_params = {**optimizer_params, **kwargs}
    
    optimizer_type = optimizer_type.lower()
    
    # Create optimizer
    if optimizer_type == 'adam':
        weight_decay = optimizer_params.get('weight_decay', 0.0)
        betas = optimizer_params.get('betas', (0.9, 0.999))
        eps = optimizer_params.get('eps', 1e-8)
        
        return optim.Adam(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_type == 'adamw':
        weight_decay = optimizer_params.get('weight_decay', 0.01)
        betas = optimizer_params.get('betas', (0.9, 0.999))
        eps = optimizer_params.get('eps', 1e-8)
        
        return optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_type == 'sgd':
        momentum = optimizer_params.get('momentum', 0.9)
        weight_decay = optimizer_params.get('weight_decay', 0.0)
        nesterov = optimizer_params.get('nesterov', False)
        
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov
        )
    
    elif optimizer_type == 'rmsprop':
        alpha = optimizer_params.get('alpha', 0.99)
        eps = optimizer_params.get('eps', 1e-8)
        weight_decay = optimizer_params.get('weight_decay', 0.0)
        momentum = optimizer_params.get('momentum', 0.0)
        
        return optim.RMSprop(
            model.parameters(),
            lr=lr,
            alpha=alpha,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum
        )
    
    else:
        raise ValueError(
            f"Unknown optimizer type: {optimizer_type}. "
            f"Supported types: adam, adamw, sgd, rmsprop"
        )


def get_scheduler(optimizer: optim.Optimizer,
                  config: Optional[Dict[str, Any]] = None,
                  scheduler_type: Optional[str] = None,
                  **kwargs) -> Optional[Any]:
    """
    Create learning rate scheduler based on configuration.
    
    Args:
        optimizer: PyTorch optimizer to schedule.
        config: Configuration dictionary containing scheduler settings.
        scheduler_type: Explicit scheduler type override. Options:
                       - 'step': StepLR (decay by gamma every step_size epochs)
                       - 'multistep': MultiStepLR (decay at specific milestones)
                       - 'plateau': ReduceLROnPlateau (reduce on metric plateau)
                       - 'cosine': CosineAnnealingLR (cosine annealing)
                       - 'exponential': ExponentialLR (exponential decay)
                       - 'none': No scheduler
        **kwargs: Additional scheduler-specific parameters.
    
    Returns:
        Configured scheduler, or None if scheduler_type is 'none'.
    
    Raises:
        ValueError: If scheduler type is not recognized.
    
    Examples:
        >>> config = {'training': {'scheduler': 'step', 'scheduler_params': {'step_size': 10}}}
        >>> scheduler = get_scheduler(optimizer, config)
        
        >>> # Explicit parameters
        >>> scheduler = get_scheduler(optimizer, scheduler_type='plateau', patience=5)
    """
    # Extract config parameters
    if config is not None:
        training_config = config.get('training', {})
        scheduler_type = scheduler_type or training_config.get('scheduler', 'step')
        scheduler_params = training_config.get('scheduler_params', {})
    else:
        scheduler_type = scheduler_type or 'step'
        scheduler_params = {}
    
    # Merge kwargs with scheduler_params (kwargs take precedence)
    scheduler_params = {**scheduler_params, **kwargs}
    
    if scheduler_type is None or scheduler_type.lower() == 'none':
        return None
    
    scheduler_type = scheduler_type.lower()
    
    # Create scheduler
    if scheduler_type == 'step':
        step_size = scheduler_params.get('step_size', 10)
        gamma = scheduler_params.get('gamma', 0.1)
        
        return StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
    
    elif scheduler_type == 'multistep':
        milestones = scheduler_params.get('milestones', [30, 60, 90])
        gamma = scheduler_params.get('gamma', 0.1)
        
        return MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma
        )
    
    elif scheduler_type == 'plateau':
        mode = scheduler_params.get('mode', 'max')
        factor = scheduler_params.get('factor', 0.1)
        patience = scheduler_params.get('patience', 10)
        threshold = scheduler_params.get('threshold', 1e-4)
        min_lr = scheduler_params.get('min_lr', 0.0)
        
        return ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold,
            min_lr=min_lr,
            verbose=True
        )
    
    elif scheduler_type == 'cosine':
        T_max = scheduler_params.get('T_max', 50)
        eta_min = scheduler_params.get('eta_min', 0.0)
        
        return CosineAnnealingLR(
            optimizer,
            T_max=T_max,
            eta_min=eta_min
        )
    
    elif scheduler_type == 'exponential':
        gamma = scheduler_params.get('gamma', 0.95)
        
        return ExponentialLR(
            optimizer,
            gamma=gamma
        )
    
    else:
        raise ValueError(
            f"Unknown scheduler type: {scheduler_type}. "
            f"Supported types: step, multistep, plateau, cosine, exponential, none"
        )


def get_optimizer_and_scheduler(
    model: nn.Module,
    config: Optional[Dict[str, Any]] = None
) -> Tuple[optim.Optimizer, Optional[Any]]:
    """
    Convenience function to get both optimizer and scheduler from config.
    
    Args:
        model: PyTorch model to optimize.
        config: Configuration dictionary.
    
    Returns:
        Tuple of (optimizer, scheduler).
    
    Examples:
        >>> optimizer, scheduler = get_optimizer_and_scheduler(model, config)
    """
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    return optimizer, scheduler
