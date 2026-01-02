"""
Device management utilities for automatic GPU/CPU selection.

This module provides utilities for detecting and managing compute devices
(CPU/GPU) across the application, ensuring code works on both GPU and CPU systems.
"""

import torch
from typing import Optional, Union


def get_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """
    Get the appropriate torch device, with automatic GPU detection.
    
    This function handles device selection with the following priority:
    1. If device is explicitly specified, use that (with validation)
    2. If CUDA is available, use GPU
    3. Otherwise, fall back to CPU
    
    Args:
        device: Optional device specification. Can be:
            - None: Auto-detect (GPU if available, else CPU)
            - 'cuda' or 'gpu': Use GPU (raises error if not available)
            - 'cpu': Force CPU usage
            - torch.device object: Use as-is
            - 'cuda:0', 'cuda:1', etc.: Specific GPU device
    
    Returns:
        torch.device object for the selected device.
    
    Raises:
        RuntimeError: If CUDA is requested but not available.
        ValueError: If device string is invalid.
    
    Examples:
        >>> # Auto-detect (recommended for most cases)
        >>> device = get_device()
        
        >>> # Force CPU
        >>> device = get_device('cpu')
        
        >>> # Use GPU if available, error otherwise
        >>> device = get_device('cuda')
        
        >>> # Specific GPU
        >>> device = get_device('cuda:1')
    """
    # If already a torch.device, return as-is
    if isinstance(device, torch.device):
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {device} requested but CUDA is not available"
            )
        return device
    
    # Handle string specifications
    if device is None:
        # Auto-detect: prefer GPU if available
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    device_str = str(device).lower()
    
    # Handle 'gpu' alias
    if device_str == 'gpu':
        device_str = 'cuda'
    
    # Validate CUDA availability
    if device_str.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device '{device_str}' requested but CUDA is not available. "
                f"Install CUDA-enabled PyTorch or use device='cpu'"
            )
        
        # Validate specific GPU index if provided
        if ':' in device_str:
            try:
                gpu_id = int(device_str.split(':')[1])
            except (ValueError, IndexError) as e:
                raise ValueError(f"Invalid CUDA device specification: {device_str}") from e
            
            if gpu_id >= torch.cuda.device_count():
                raise ValueError(
                    f"GPU {gpu_id} requested but only "
                    f"{torch.cuda.device_count()} GPU(s) available"
                )
    
    elif device_str != 'cpu':
        raise ValueError(
            f"Invalid device '{device}'. Must be 'cpu', 'cuda', 'gpu', "
            f"or 'cuda:N' where N is the GPU index"
        )
    
    return torch.device(device_str)


def get_device_name(device: Optional[torch.device] = None) -> str:
    """
    Get human-readable device name.
    
    Args:
        device: torch.device object. If None, uses the default device.
    
    Returns:
        String describing the device (e.g., "NVIDIA GeForce RTX 3080" or "CPU").
    
    Examples:
        >>> device = get_device()
        >>> print(get_device_name(device))
        NVIDIA Quadro P400
    """
    if device is None:
        device = get_device()
    
    if device.type == 'cuda':
        gpu_id = device.index if device.index is not None else 0
        return torch.cuda.get_device_name(gpu_id)
    else:
        return "CPU"


def get_device_info() -> dict:
    """
    Get comprehensive device information.
    
    Returns:
        Dictionary containing device information:
        - cuda_available: Whether CUDA is available
        - device_count: Number of CUDA devices
        - current_device: Default device
        - devices: List of available devices with details
    
    Examples:
        >>> info = get_device_info()
        >>> print(f"Using {info['current_device']}")
        >>> for dev in info['devices']:
        ...     print(f"  {dev['name']}: {dev['memory_total_gb']:.2f} GB")
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': 0,
        'current_device': get_device(),
        'devices': []
    }
    
    if torch.cuda.is_available():
        info['device_count'] = torch.cuda.device_count()
        
        for i in range(info['device_count']):
            device_info = {
                'id': i,
                'name': torch.cuda.get_device_name(i),
                'capability': torch.cuda.get_device_capability(i),
                'memory_total_gb': torch.cuda.get_device_properties(i).total_memory / (1024**3)
            }
            info['devices'].append(device_info)
    
    return info


def move_to_device(obj, device: Optional[Union[str, torch.device]] = None):
    """
    Move tensor, model, or collection to device.
    
    This is a convenience wrapper that handles device placement for:
    - torch.Tensor
    - torch.nn.Module
    - Lists/tuples of tensors
    - Dictionaries with tensor values
    
    Args:
        obj: Object to move (tensor, model, list, dict, etc.)
        device: Target device. If None, uses auto-detected device.
    
    Returns:
        Object moved to the specified device.
    
    Examples:
        >>> model = move_to_device(model)  # Auto-detect device
        >>> tensor = move_to_device(tensor, 'cuda')  # Specific device
        >>> batch = move_to_device({'images': x, 'labels': y})  # Dict
    """
    target_device = get_device(device)
    
    # Handle different types
    if isinstance(obj, (torch.Tensor, torch.nn.Module)):
        return obj.to(target_device)
    
    elif isinstance(obj, (list, tuple)):
        moved = [move_to_device(item, target_device) for item in obj]
        return type(obj)(moved)  # Preserve list vs tuple
    
    elif isinstance(obj, dict):
        return {k: move_to_device(v, target_device) for k, v in obj.items()}
    
    else:
        # Return as-is for unsupported types
        return obj


def print_device_info():
    """
    Print comprehensive device information to console.
    
    Useful for debugging and verifying setup.
    
    Examples:
        >>> print_device_info()
        Device Information:
        ==================
        CUDA Available: True
        Device Count: 1
        Current Device: cuda:0
        
        Available Devices:
        - GPU 0: NVIDIA Quadro P400
          Capability: (6, 1)
          Memory: 2.00 GB
    """
    info = get_device_info()
    
    print("Device Information:")
    print("=" * 50)
    print(f"CUDA Available: {info['cuda_available']}")
    print(f"Device Count: {info['device_count']}")
    print(f"Current Device: {info['current_device']}")
    
    if info['devices']:
        print("\nAvailable Devices:")
        for dev in info['devices']:
            print(f"- GPU {dev['id']}: {dev['name']}")
            print(f"  Capability: {dev['capability']}")
            print(f"  Memory: {dev['memory_total_gb']:.2f} GB")
    else:
        print("\nNo GPU devices available. Using CPU.")
    
    print("=" * 50)


# Convenience function to check if running on GPU
def is_gpu_available() -> bool:
    """
    Check if GPU is available.
    
    Returns:
        True if CUDA GPU is available, False otherwise.
    """
    return torch.cuda.is_available()


# Convenience function to get default device
def default_device() -> torch.device:
    """
    Get the default device (GPU if available, else CPU).
    
    Returns:
        torch.device for the default device.
    """
    return get_device()
