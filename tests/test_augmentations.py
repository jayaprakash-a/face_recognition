"""
Unit tests for data augmentation module.

Tests the FaceAugmentation class and related functions to ensure
proper augmentation behavior and reproducibility.
"""

import pytest
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile

from src.data.augmentations import (
    FaceAugmentation,
    get_augmentation_from_config,
    denormalize,
    AugmentationVisualizer
)


@pytest.fixture
def sample_image():
    """Create a sample RGB image for testing."""
    # Create a 224x224 RGB image with random pixels
    img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(img_array)


@pytest.fixture
def sample_image_file(tmp_path):
    """Create a temporary image file for testing."""
    img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    img_path = tmp_path / "test_image.jpg"
    img.save(img_path)
    
    return str(img_path)


class TestFaceAugmentationInit:
    """Test FaceAugmentation initialization."""
    
    def test_init_default_params(self):
        """Test initialization with default parameters."""
        aug = FaceAugmentation()
        
        assert aug.image_size == 112
        assert aug.rotation_degrees == 15
        assert aug.horizontal_flip is True
        assert aug.vertical_flip is False
        assert aug.color_jitter_enabled is True
    
    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        aug = FaceAugmentation(
            image_size=224,
            rotation_degrees=30,
            horizontal_flip=False,
            vertical_flip=True,
            color_jitter=False
        )
        
        assert aug.image_size == 224
        assert aug.rotation_degrees == 30
        assert aug.horizontal_flip is False
        assert aug.vertical_flip is True
        assert aug.color_jitter_enabled is False
    
    def test_transforms_created(self):
        """Test that train and val transforms are created."""
        aug = FaceAugmentation()
        
        assert aug.train_transform is not None
        assert aug.val_transform is not None


class TestTransformOutput:
    """Test transform output properties."""
    
    def test_train_transform_output_shape(self, sample_image):
        """Test that training transform produces correct output shape."""
        aug = FaceAugmentation(image_size=112)
        
        output = aug.get_train_transform()(sample_image)
        
        assert isinstance(output, torch.Tensor)
        assert output.shape == (3, 112, 112)  # C, H, W
    
    def test_val_transform_output_shape(self, sample_image):
        """Test that validation transform produces correct output shape."""
        aug = FaceAugmentation(image_size=224)
        
        output = aug.get_val_transform()(sample_image)
        
        assert isinstance(output, torch.Tensor)
        assert output.shape == (3, 224, 224)
    
    def test_output_value_range_normalized(self, sample_image):
        """Test that normalized output is in expected range."""
        aug = FaceAugmentation(normalize=True)
        
        output = aug.get_train_transform()(sample_image)
        
        # With mean=0.5, std=0.5, values should be roughly in [-1, 1]
        assert output.min() >= -3.0  # Allow some margin
        assert output.max() <= 3.0
    
    def test_output_value_range_unnormalized(self, sample_image):
        """Test that unnormalized output is in [0, 1]."""
        aug = FaceAugmentation(normalize=False)
        
        output = aug.get_train_transform()(sample_image)
        
        assert output.min() >= 0.0
        assert output.max() <= 1.0


class TestCallMethod:
    """Test the __call__ method."""
    
    def test_call_training_mode(self, sample_image):
        """Test calling augmentation in training mode."""
        aug = FaceAugmentation(image_size=112)
        
        output = aug(sample_image, is_training=True)
        
        assert isinstance(output, torch.Tensor)
        assert output.shape == (3, 112, 112)
    
    def test_call_validation_mode(self, sample_image):
        """Test calling augmentation in validation mode."""
        aug = FaceAugmentation(image_size=112)
        
        output = aug(sample_image, is_training=False)
        
        assert isinstance(output, torch.Tensor)
        assert output.shape == (3, 112, 112)
    
    def test_call_default_is_training(self, sample_image):
        """Test that default mode is training."""
        aug = FaceAugmentation()
        
        # Should use training transform by default
        output1 = aug(sample_image)
        output2 = aug(sample_image, is_training=True)
        
        # Both should be tensors with same shape
        assert output1.shape == output2.shape


class TestDeterministicBehavior:
    """Test deterministic behavior of transformations."""
    
    def test_val_transform_deterministic(self, sample_image):
        """Test that validation transform is deterministic."""
        aug = FaceAugmentation()
        
        output1 = aug(sample_image, is_training=False)
        output2 = aug(sample_image, is_training=False)
        
        # Validation transform should be deterministic
        assert torch.allclose(output1, output2)
    
    def test_train_transform_varies(self, sample_image):
        """Test that training transform produces different outputs."""
        aug = FaceAugmentation(
            rotation_degrees=15,
            horizontal_flip=True
        )
        
        outputs = [aug(sample_image, is_training=True) for _ in range(5)]
        
        # At least one output should be different (with high probability)
        # Check if any pair of outputs differs
        all_same = all(torch.allclose(outputs[0], out) for out in outputs[1:])
        
        # With augmentation, they should NOT all be the same
        assert not all_same


class TestAugmentationComponents:
    """Test individual augmentation components."""
    
    def test_rotation_disabled(self, sample_image):
        """Test that rotation can be disabled."""
        aug = FaceAugmentation(rotation_degrees=0)
        
        # With rotation=0, should be more consistent
        # (though still has ColorJitter by default)
        output = aug(sample_image, is_training=True)
        assert output.shape == (3, 112, 112)
    
    def test_horizontal_flip_disabled(self, sample_image):
        """Test that horizontal flip can be disabled."""
        aug = FaceAugmentation(horizontal_flip=False)
        
        output = aug(sample_image, is_training=True)
        assert output.shape == (3, 112, 112)
    
    def test_vertical_flip_enabled(self, sample_image):
        """Test that vertical flip can be enabled."""
        aug = FaceAugmentation(vertical_flip=True)
        
        output = aug(sample_image, is_training=True)
        assert output.shape == (3, 112, 112)
    
    def test_color_jitter_disabled(self, sample_image):
        """Test that color jitter can be disabled."""
        aug = FaceAugmentation(color_jitter=False)
        
        output = aug(sample_image, is_training=True)
        assert output.shape == (3, 112, 112)
    
    def test_normalization_disabled(self, sample_image):
        """Test that normalization can be disabled."""
        aug = FaceAugmentation(normalize=False)
        
        output = aug(sample_image, is_training=True)
        
        # Without normalization, values should be in [0, 1]
        assert output.min() >= 0.0
        assert output.max() <= 1.0


class TestDenormalize:
    """Test denormalization function."""
    
    def test_denormalize_identity(self):
        """Test denormalization with identity parameters."""
        tensor = torch.rand(3, 112, 112)
        
        denorm = denormalize(tensor, mean=(0, 0, 0), std=(1, 1, 1))
        
        assert torch.allclose(tensor, denorm)
    
    def test_denormalize_standard(self):
        """Test denormalization with standard parameters."""
        # Create a normalized tensor
        tensor = torch.randn(3, 112, 112)
        
        denorm = denormalize(tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        
        # Output should be clamped to [0, 1]
        assert denorm.min() >= 0.0
        assert denorm.max() <= 1.0
    
    def test_denormalize_preserves_shape(self):
        """Test that denormalization preserves tensor shape."""
        tensor = torch.randn(3, 224, 224)
        
        denorm = denormalize(tensor)
        
        assert denorm.shape == tensor.shape
    
    def test_denormalize_inverse(self):
        """Test that denormalize is inverse of normalize."""
        # Create original tensor in [0, 1]
        original = torch.rand(3, 112, 112)
        
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        
        # Normalize
        normalized = original.clone()
        for t, m, s in zip(normalized, mean, std):
            t.sub_(m).div_(s)
        
        # Denormalize
        recovered = denormalize(normalized, mean, std)
        
        # Should recover original (approximately)
        assert torch.allclose(original, recovered, atol=1e-6)


class TestAugmentationVisualizer:
    """Test augmentation visualization."""
    
    def test_visualizer_init(self):
        """Test visualizer initialization."""
        aug = FaceAugmentation()
        viz = AugmentationVisualizer(aug)
        
        assert viz.augmentation is aug
    
    def test_generate_samples(self, sample_image):
        """Test generating augmented samples."""
        aug = FaceAugmentation()
        viz = AugmentationVisualizer(aug)
        
        samples = viz.generate_samples(sample_image, num_samples=5)
        
        assert len(samples) == 5
        for sample in samples:
            assert isinstance(sample, torch.Tensor)
            assert sample.shape == (3, 112, 112)
    
    def test_generate_samples_different_num(self, sample_image):
        """Test generating different numbers of samples."""
        aug = FaceAugmentation()
        viz = AugmentationVisualizer(aug)
        
        for num in [1, 3, 8]:
            samples = viz.generate_samples(sample_image, num_samples=num)
            assert len(samples) == num
    
    def test_visualize_augmentations_saves_file(self, sample_image_file, tmp_path):
        """Test that visualization saves to file."""
        aug = FaceAugmentation()
        viz = AugmentationVisualizer(aug)
        
        output_path = tmp_path / "vis.png"
        
        viz.visualize_augmentations(
            image_path=sample_image_file,
            num_samples=4,
            save_path=str(output_path)
        )
        
        assert output_path.exists()
        assert output_path.stat().st_size > 0


class TestConfigIntegration:
    """Test integration with configuration system."""
    
    def test_get_augmentation_from_config_training(self, tmp_path):
        """Test getting training augmentation from config."""
        # Create a minimal config
        config_content = """
training:
  batch_size: 32
  learning_rate: 0.001

model:
  input_size: 112
  
data:
  raw_data_path: "data/raw"
  
augmentation:
  rotation_degrees: 15
  horizontal_flip: true
  vertical_flip: false
  color_jitter: true
  brightness: 0.2
  contrast: 0.2
  saturation: 0.2
  hue: 0.1
"""
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(config_content)
        
        transform = get_augmentation_from_config(str(config_path), is_training=True)
        
        assert transform is not None
        assert callable(transform)
    
    def test_get_augmentation_from_config_validation(self, tmp_path):
        """Test getting validation augmentation from config."""
        config_content = """
training:
  batch_size: 32
  learning_rate: 0.001

model:
  input_size: 224
  
data:
  raw_data_path: "data/raw"
  
augmentation:
  rotation_degrees: 20
  horizontal_flip: false
  vertical_flip: true
  color_jitter: false
  brightness: 0.3
  contrast: 0.3
  saturation: 0.3
  hue: 0.15
"""
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(config_content)
        
        transform = get_augmentation_from_config(str(config_path), is_training=False)
        
        assert transform is not None
        assert callable(transform)


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_very_small_image(self):
        """Test augmentation with very small input image."""
        aug = FaceAugmentation(image_size=112)
        
        # Create a tiny image
        tiny_img = Image.new('RGB', (10, 10), color='red')
        
        output = aug(tiny_img, is_training=True)
        
        # Should still resize to target size
        assert output.shape == (3, 112, 112)
    
    def test_very_large_image(self):
        """Test augmentation with very large input image."""
        aug = FaceAugmentation(image_size=112)
        
        # Create a large image
        large_array = np.random.randint(0, 256, (1000, 1000, 3), dtype=np.uint8)
        large_img = Image.fromarray(large_array)
        
        output = aug(large_img, is_training=True)
        
        # Should resize to target size
        assert output.shape == (3, 112, 112)
    
    def test_grayscale_image_converted(self):
        """Test that grayscale images are handled."""
        aug = FaceAugmentation()
        
        # Create grayscale image
        gray_img = Image.new('L', (224, 224), color=128)
        # Convert to RGB (as would happen in dataset)
        rgb_img = gray_img.convert('RGB')
        
        output = aug(rgb_img, is_training=True)
        
        assert output.shape == (3, 112, 112)


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
