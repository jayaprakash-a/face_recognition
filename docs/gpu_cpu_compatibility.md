# GPU/CPU Compatibility Guide

## Overview

This project is designed to work seamlessly on both GPU and CPU systems. The device management utilities in `src/utils/device.py` handle automatic hardware detection and device placement, ensuring your code runs efficiently regardless of the available hardware.

## Quick Start

### Basic Usage

```python
from src.utils.device import get_device, move_to_device

# Auto-detect best device (GPU if available, else CPU)
device = get_device()

# Create and move model to device
model = MyModel()
model = model.to(device)

# Move data to device
data = torch.randn(32, 3, 224, 224)
data = data.to(device)
```

### Using Helper Functions

```python
from src.utils.device import move_to_device

# Automatically move to best device
model = move_to_device(model)

# Move batch of data (works with dicts, lists, tuples)
batch = {
    'images': torch.randn(32, 3, 224, 224),
    'labels': torch.randint(0, 10, (32,))
}
batch = move_to_device(batch)
```

## Device Utilities API

### `get_device(device=None)`

Get appropriate torch device with automatic GPU detection.

**Parameters:**

- `device` (str, torch.device, or None):
  - `None`: Auto-detect (GPU if available, else CPU) - **Recommended**
  - `'cpu'`: Force CPU usage
  - `'cuda'` or `'gpu'`: Use GPU (raises error if not available)
  - `'cuda:0'`, `'cuda:1'`, etc.: Specific GPU device

**Returns:** `torch.device`

**Examples:**

```python
# Auto-detect (recommended)
device = get_device()

# Force CPU
device = get_device('cpu')

# Use specific GPU
device = get_device('cuda:0')
```

### `move_to_device(obj, device=None)`

Move tensor, model, or collection to device.

**Parameters:**

- `obj`: Object to move (tensor, model, list, dict, etc.)
- `device`: Target device (None for auto-detect)

**Returns:** Object moved to specified device

**Examples:**

```python
# Move model
model = move_to_device(model)

# Move batch dictionary
batch = move_to_device({'x': x, 'y': y})

# Move to specific device
tensor = move_to_device(tensor, 'cuda')
```

### `get_device_info()`

Get comprehensive device information.

**Returns:** Dictionary with:

- `cuda_available`: Whether CUDA is available
- `device_count`: Number of CUDA devices
- `current_device`: Default device
- `devices`: List of available devices with details

**Example:**

```python
info = get_device_info()
print(f"CUDA available: {info['cuda_available']}")
print(f"Using: {info['current_device']}")
```

### `print_device_info()`

Print formatted device information to console.

**Example:**

```python
from src.utils.device import print_device_info

print_device_info()
# Output:
# Device Information:
# ==================================================
# CUDA Available: True
# Device Count: 1
# Current Device: cuda
#
# Available Devices:
# - GPU 0: Quadro P400
#   Capability: (6, 1)
#   Memory: 2.00 GB
# ==================================================
```

### `is_gpu_available()`

Check if GPU is available.

**Returns:** `bool`

### `get_device_name(device=None)`

Get human-readable device name.

**Returns:** String (e.g., "NVIDIA Quadro P400" or "CPU")

## Complete Examples

### Example 1: Training Loop

```python
from src.utils.device import get_device, move_to_device
import torch
import torch.nn as nn

# Setup
device = get_device()
model = MyModel().to(device)
optimizer = torch.optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

# Training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        # Move batch to device
        batch = move_to_device(batch, device)

        # Forward pass
        outputs = model(batch['images'])
        loss = criterion(outputs, batch['labels'])

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Example 2: Face Recognition Inference

```python
from src.utils.device import move_to_device, get_device_name
from src.models.face_recognition_net import create_model

# Create model and move to device
config = {...}
model = create_model(config)
model = move_to_device(model)
model.eval()

print(f"Running inference on: {get_device_name()}")

# Process images
with torch.no_grad():
    images = load_face_images()  # Returns torch.Tensor
    images = move_to_device(images)
    embeddings = model(images, return_embedding=True)

# embeddings are automatically on the correct device
```

### Example 3: Multi-GPU Selection

```python
from src.utils.device import get_device

# Use specific GPU if you have multiple
device = get_device('cuda:1')  # Use second GPU

model = MyModel().to(device)
```

### Example 4: CPU-Only for Debugging

```python
from src.utils.device import get_device

# Force CPU usage for debugging
device = get_device('cpu')

model = MyModel().to(device)
# Now runs on CPU regardless of GPU availability
```

## Best Practices

### ✅ Do This

```python
# Auto-detect device
device = get_device()

# Use helper for convenience
model = move_to_device(model)
data = move_to_device(data)

# Check device availability
from src.utils.device import is_gpu_available
if is_gpu_available():
    print("Training with GPU acceleration")
```

### ❌ Don't Do This

```python
# Don't hardcode CUDA without checking
model = model.cuda()  # Fails on CPU-only systems

# Don't manually check CUDA everywhere
if torch.cuda.is_available():
    model = model.to('cuda')
else:
    model = model.to('cpu')
# Use get_device() instead!

# Don't assume CUDA:0 exists
device = torch.device('cuda:0')  # May not exist
# Use get_device('cuda') instead
```

## Environment Setup

### Automatic Setup (Recommended)

```bash
# Run setup script to auto-detect GPU and install appropriate PyTorch
python setup_environment.py
```

This will:

1. Detect your GPU hardware
2. Install PyTorch with CUDA support (if GPU available)
3. Install CPU-only PyTorch (if no GPU)
4. Create `device_config.py` with your system info

### Manual Setup

See [SETUP.md](../SETUP.md) for manual installation instructions.

## Verification

Test that everything works:

```bash
# Check device detection
python -c "from src.utils.device import print_device_info; print_device_info()"

# Run device tests
pytest tests/test_device.py -v

# Run example demonstrations
python examples/device_usage_examples.py
```

## Troubleshooting

### GPU Not Detected

**Problem:** `get_device()` returns CPU even though you have a GPU.

**Solutions:**

1. Check GPU driver: `nvidia-smi`
2. Verify PyTorch CUDA installation:
   ```python
   import torch
   print(torch.cuda.is_available())
   print(torch.version.cuda)
   ```
3. Reinstall PyTorch with CUDA:
   ```bash
   python setup_environment.py
   # or manually:
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   ```

### Out of Memory Errors

**Problem:** `RuntimeError: CUDA out of memory`

**Solutions:**

1. Reduce batch size
2. Use mixed precision training (FP16)
3. Enable gradient checkpointing
4. Fall back to CPU:
   ```python
   device = get_device('cpu')
   ```

### Device Mismatch Errors

**Problem:** `RuntimeError: Expected all tensors to be on the same device`

**Solution:** Use `move_to_device()` consistently:

```python
# Move everything to the same device
model = move_to_device(model)
batch = move_to_device(batch)
```

## Performance Considerations

### GPU vs CPU

**GPU Advantages:**

- 10-100x faster for large batches
- Better for training
- Efficient for large models

**CPU Advantages:**

- No memory limitations
- Better for small batches
- Good for inference on single images
- More deterministic results

### When to Use CPU

```python
device = get_device('cpu')
```

Use CPU when:

- Debugging numerical issues
- Processing single images
- Limited GPU memory
- Deploying to CPU-only servers

### When to Use GPU

```python
device = get_device('cuda')  # or get_device() for auto
```

Use GPU when:

- Training models
- Processing large batches
- Running many inferences
- Maximum performance needed

## Code Compatibility Checklist

To ensure your code works on both GPU and CPU:

- [ ] Use `get_device()` instead of hardcoding `'cuda'` or `'cpu'`
- [ ] Use `move_to_device()` for models and data
- [ ] Never use `.cuda()` directly
- [ ] Test on both GPU and CPU systems
- [ ] Handle both cases in error messages
- [ ] Document device requirements
- [ ] Include device info in logs

## Additional Resources

- [PyTorch Device Documentation](https://pytorch.org/docs/stable/tensor_attributes.html#torch.device)
- [CUDA Best Practices](https://pytorch.org/docs/stable/notes/cuda.html)
- [Examples](../examples/device_usage_examples.py) - Complete working examples
- [Tests](../tests/test_device.py) - Unit tests for device utilities
