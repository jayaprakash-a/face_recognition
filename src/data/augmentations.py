"""
Data augmentation module for face recognition.

This module provides augmentation transforms to improve model generalization
by creating diverse training samples through geometric and color transformations.
"""

from typing import Optional, Tuple, List, Callable
import torch
from torchvision import transforms
from PIL import Image
import numpy as np


class FaceAugmentation:
    """
    Augmentation pipeline for face recognition dataset.
    
    Applies a series of transformations including rotation, flipping,
    and color jittering to increase training data diversity.
    """
    
    def __init__(self,
                 image_size: int = 112,
                 rotation_degrees: float = 15,
                 horizontal_flip: bool = True,
                 vertical_flip: bool = False,
                 color_jitter: bool = True,
                 brightness: float = 0.2,
                 contrast: float = 0.2,
                 saturation: float = 0.2,
                 hue: float = 0.1,
                 normalize: bool = True,
                 mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
                 std: Tuple[float, float, float] = (0.5, 0.5, 0.5)):
        """
        Initialize augmentation pipeline.
        
        Args:
            image_size: Target image size (square).
            rotation_degrees: Max rotation angle in degrees.
            horizontal_flip: Enable random horizontal flipping.
            vertical_flip: Enable random vertical flipping.
            color_jitter: Enable color jittering.
            brightness: Brightness jitter factor.
            contrast: Contrast jitter factor.
            saturation: Saturation jitter factor.
            hue: Hue jitter factor.
            normalize: Apply normalization.
            mean: Mean values for normalization (per channel).
            std: Std values for normalization (per channel).
        """
        self.image_size = image_size
        self.rotation_degrees = rotation_degrees
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.color_jitter_enabled = color_jitter
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.normalize_enabled = normalize
        self.mean = mean
        self.std = std
        
        self.train_transform = self._build_train_transform()
        self.val_transform = self._build_val_transform()
    
    def _build_train_transform(self) -> transforms.Compose:
        """
        Build training augmentation pipeline.
        
        Returns:
            Composed transforms for training.
        """
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),
        ]
        
        # Random rotation
        if self.rotation_degrees > 0:
            transform_list.append(
                transforms.RandomRotation(degrees=self.rotation_degrees)
            )
        
        # Random horizontal flip
        if self.horizontal_flip:
            transform_list.append(
                transforms.RandomHorizontalFlip(p=0.5)
            )
        
        # Random vertical flip
        if self.vertical_flip:
            transform_list.append(
                transforms.RandomVerticalFlip(p=0.5)
            )
        
        # Color jitter
        if self.color_jitter_enabled:
            transform_list.append(
                transforms.ColorJitter(
                    brightness=self.brightness,
                    contrast=self.contrast,
                    saturation=self.saturation,
                    hue=self.hue
                )
            )
        
        # Convert to tensor
        transform_list.append(transforms.ToTensor())
        
        # Normalize
        if self.normalize_enabled:
            transform_list.append(
                transforms.Normalize(mean=self.mean, std=self.std)
            )
        
        return transforms.Compose(transform_list)
    
    def _build_val_transform(self) -> transforms.Compose:
        """
        Build validation/test transform pipeline (no augmentation).
        
        Returns:
            Composed transforms for validation/testing.
        """
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ]
        
        if self.normalize_enabled:
            transform_list.append(
                transforms.Normalize(mean=self.mean, std=self.std)
            )
        
        return transforms.Compose(transform_list)
    
    def get_train_transform(self) -> transforms.Compose:
        """Get training transform pipeline."""
        return self.train_transform
    
    def get_val_transform(self) -> transforms.Compose:
        """Get validation/test transform pipeline."""
        return self.val_transform
    
    def __call__(self, image: Image.Image, is_training: bool = True) -> torch.Tensor:
        """
        Apply augmentation to an image.
        
        Args:
            image: PIL Image.
            is_training: Whether to apply training augmentations.
            
        Returns:
            Transformed image tensor.
        """
        if is_training:
            return self.train_transform(image)
        else:
            return self.val_transform(image)


def get_augmentation_from_config(config_path: str = "configs/config.yaml",
                                 is_training: bool = True) -> Callable:
    """
    Create augmentation pipeline from configuration file.
    
    Args:
        config_path: Path to configuration file.
        is_training: Whether to get training or validation transforms.
        
    Returns:
        Transform function.
    """
    from src.utils.config_loader import Config
    
    config = Config(config_path)
    
    augmentation = FaceAugmentation(
        image_size=config.get("model.input_size"),
        rotation_degrees=config.get("augmentation.rotation_degrees"),
        horizontal_flip=config.get("augmentation.horizontal_flip"),
        vertical_flip=config.get("augmentation.vertical_flip"),
        color_jitter=config.get("augmentation.color_jitter"),
        brightness=config.get("augmentation.brightness"),
        contrast=config.get("augmentation.contrast"),
        saturation=config.get("augmentation.saturation"),
        hue=config.get("augmentation.hue"),
    )
    
    if is_training:
        return augmentation.get_train_transform()
    else:
        return augmentation.get_val_transform()


def denormalize(tensor: torch.Tensor,
               mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
               std: Tuple[float, float, float] = (0.5, 0.5, 0.5)) -> torch.Tensor:
    """
    Denormalize a normalized tensor for visualization.
    
    Args:
        tensor: Normalized image tensor (C, H, W).
        mean: Mean values used for normalization.
        std: Std values used for normalization.
        
    Returns:
        Denormalized tensor.
    """
    tensor = tensor.clone()
    
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    
    return torch.clamp(tensor, 0, 1)


class AugmentationVisualizer:
    """
    Visualize augmentation effects on sample images.
    """
    
    def __init__(self, augmentation: FaceAugmentation):
        """
        Initialize visualizer.
        
        Args:
            augmentation: FaceAugmentation instance.
        """
        self.augmentation = augmentation
    
    def generate_samples(self, 
                        image: Image.Image, 
                        num_samples: int = 8) -> List[torch.Tensor]:
        """
        Generate multiple augmented versions of an image.
        
        Args:
            image: Input PIL Image.
            num_samples: Number of augmented samples to generate.
            
        Returns:
            List of augmented image tensors.
        """
        samples = []
        
        for _ in range(num_samples):
            augmented = self.augmentation(image, is_training=True)
            samples.append(augmented)
        
        return samples
    
    def visualize_augmentations(self,
                              image_path: str,
                              num_samples: int = 8,
                              save_path: Optional[str] = None) -> None:
        """
        Visualize augmentation effects and optionally save.
        
        Args:
            image_path: Path to input image.
            num_samples: Number of augmented samples.
            save_path: Optional path to save visualization.
        """
        import matplotlib.pyplot as plt
        from torchvision.utils import make_grid
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Generate samples
        samples = self.generate_samples(image, num_samples)
        
        # Original image (with val transform)
        original = self.augmentation(image, is_training=False)
        
        # Denormalize for visualization
        if self.augmentation.normalize_enabled:
            original = denormalize(original, 
                                 self.augmentation.mean, 
                                 self.augmentation.std)
            samples = [denormalize(s, 
                                  self.augmentation.mean,
                                  self.augmentation.std) 
                      for s in samples]
        
        # Create grid
        all_images = [original] + samples
        grid = make_grid(all_images, nrow=3, padding=2, normalize=False)
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(grid.permute(1, 2, 0).cpu().numpy())
        ax.axis('off')
        ax.set_title('Original (top-left) vs Augmented Samples', fontsize=14)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser(
        description="Visualize data augmentations"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="logs/augmentation_vis.png",
        help="Path to save visualization"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of augmented samples to generate"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Load config and create augmentation
    from src.utils.config_loader import Config
    config = Config(args.config)
    
    augmentation = FaceAugmentation(
        image_size=config.get("model.input_size"),
        rotation_degrees=config.get("augmentation.rotation_degrees"),
        horizontal_flip=config.get("augmentation.horizontal_flip"),
        vertical_flip=config.get("augmentation.vertical_flip"),
        color_jitter=config.get("augmentation.color_jitter"),
        brightness=config.get("augmentation.brightness"),
        contrast=config.get("augmentation.contrast"),
        saturation=config.get("augmentation.saturation"),
        hue=config.get("augmentation.hue"),
    )
    
    # Create visualizer
    visualizer = AugmentationVisualizer(augmentation)
    
    # Create output directory
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    # Visualize
    visualizer.visualize_augmentations(
        image_path=args.image,
        num_samples=args.num_samples,
        save_path=args.output
    )
