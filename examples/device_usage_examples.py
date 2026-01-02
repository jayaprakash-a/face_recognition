"""
Example: Using Device Utilities for GPU/CPU Compatibility

This example demonstrates how to write code that works seamlessly on both
GPU and CPU systems using the device utilities.
"""

import torch
import torch.nn as nn
from src.utils.device import (
    get_device,
    move_to_device,
    print_device_info,
    get_device_name
)
from src.models.face_recognition_net import create_model


def example_basic_usage():
    """Basic device detection and usage."""
    print("=" * 60)
    print("Example 1: Basic Device Usage")
    print("=" * 60)
    
    # Auto-detect best device (GPU if available, else CPU)
    device = get_device()
    print(f"Using device: {device} ({get_device_name(device)})")
    
    # Create a simple model
    model = nn.Linear(10, 5)
    
    # Move model to device
    model = model.to(device)
    
    # Create input tensor
    x = torch.randn(4, 10)
    
    # Move input to device
    x = x.to(device)
    
    # Forward pass
    output = model(x)
    
    print(f"Input device: {x.device}")
    print(f"Output device: {output.device}")
    print(f"Output shape: {output.shape}")
    print()


def example_with_move_to_device():
    """Using the move_to_device helper for cleaner code."""
    print("=" * 60)
    print("Example 2: Using move_to_device Helper")
    print("=" * 60)
    
    # Create model
    model = nn.Sequential(
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32)
    )
    
    # Move to device automatically
    model = move_to_device(model)
    
    # Create batch of data
    batch = {
        'features': torch.randn(16, 128),
        'labels': torch.randint(0, 10, (16,))
    }
    
    # Move entire batch to device
    batch = move_to_device(batch)
    
    # Forward pass
    with torch.no_grad():
        output = model(batch['features'])
    
    print(f"Model device: {next(model.parameters()).device}")
    print(f"Features device: {batch['features'].device}")
    print(f"Labels device: {batch['labels'].device}")
    print(f"Output shape: {output.shape}")
    print()


def example_face_recognition_model():
    """Using device utilities with face recognition model."""
    print("=" * 60)
    print("Example 3: Face Recognition Model")
    print("=" * 60)
    
    # Create face recognition model with default config
    config = {
        'model': {
            'num_classes': 100,
            'embedding_dim': 128,
            'dropout': 0.3,
            'input_size': 112
        }
    }
    model = create_model(config)
    
    # Move to best available device
    device = get_device()
    model = model.to(device)
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Device: {device} ({get_device_name(device)})")
    print(f"Parameters: {model.get_num_parameters():,}")
    
    # Simulate face recognition inference
    face_images = torch.randn(8, 3, 112, 112)  # Batch of 8 faces
    face_images = face_images.to(device)
    
    model.eval()
    with torch.no_grad():
        embeddings = model(face_images, return_embedding=True)
    
    print(f"Input shape: {face_images.shape}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Embeddings device: {embeddings.device}")
    print()


def example_explicit_device_control():
    """Explicit device control for special cases."""
    print("=" * 60)
    print("Example 4: Explicit Device Control")
    print("=" * 60)
    
    # Force CPU usage even if GPU is available
    # (useful for debugging or comparing performance)
    cpu_device = get_device('cpu')
    print(f"Forced CPU: {cpu_device}")
    
    model_cpu = nn.Linear(10, 5).to(cpu_device)
    x_cpu = torch.randn(2, 10).to(cpu_device)
    
    with torch.no_grad():
        output_cpu = model_cpu(x_cpu)
    
    print(f"CPU output device: {output_cpu.device}")
    
    # Use GPU if available
    try:
        gpu_device = get_device('cuda')
        print(f"GPU device: {gpu_device}")
        
        model_gpu = nn.Linear(10, 5).to(gpu_device)
        x_gpu = torch.randn(2, 10).to(gpu_device)
        
        with torch.no_grad():
            output_gpu = model_gpu(x_gpu)
        
        print(f"GPU output device: {output_gpu.device}")
    except RuntimeError as e:
        print(f"GPU not available: {e}")
    
    print()


def example_training_loop():
    """Typical training loop with device management."""
    print("=" * 60)
    print("Example 5: Training Loop Pattern")
    print("=" * 60)
    
    # Setup
    device = get_device()
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5)
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training on: {device} ({get_device_name(device)})")
    
    # Simulate training for a few steps
    model.train()
    for step in range(3):
        # Simulate batch
        x = torch.randn(32, 10)
        y = torch.randint(0, 5, (32,))
        
        # Move to device
        x, y = move_to_device(x, device), move_to_device(y, device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        print(f"Step {step + 1}: loss = {loss.item():.4f}, device = {loss.device}")
    
    print("Training completed successfully!")
    print()


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("Device Utilities Examples")
    print("=" * 60)
    print()
    
    # Show device information
    print_device_info()
    print()
    
    # Run examples
    example_basic_usage()
    example_with_move_to_device()
    example_face_recognition_model()
    example_explicit_device_control()
    example_training_loop()
    
    print("=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
    
    print("\nKey Takeaways:")
    print("1. Use get_device() for automatic GPU/CPU detection")
    print("2. Use move_to_device() for convenient device placement")
    print("3. Code works identically on GPU and CPU systems")
    print("4. No need to check torch.cuda.is_available() manually")
    print("5. Explicit device control available when needed")


if __name__ == '__main__':
    main()
