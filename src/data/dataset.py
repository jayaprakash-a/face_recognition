"""
PyTorch Dataset implementation for face recognition.

This module provides a custom Dataset class for loading and preprocessing
face images with their corresponding labels.
"""

import os
from pathlib import Path
from typing import Optional, Callable, Tuple, List, Dict
import torch
from torch.utils.data import Dataset
from PIL import Image


class FaceRecognitionDataset(Dataset):
    """
    PyTorch Dataset for face recognition.
    
    Loads face images from a directory structure where each subdirectory
    represents a class (person).
    
    Directory structure:
        data_root/
        ├── person1/
        │   ├── img1.jpg
        │   ├── img2.jpg
        │   └── ...
        ├── person2/
        │   └── ...
        └── ...
    """
    
    def __init__(self,
                 data_root: str,
                 transform: Optional[Callable] = None,
                 image_extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
        """
        Initialize the dataset.
        
        Args:
            data_root: Root directory containing class subdirectories.
            transform: Optional transform to apply to images.
            image_extensions: Tuple of valid image file extensions.
        """
        self.data_root = Path(data_root)
        self.transform = transform
        self.image_extensions = image_extensions
        
        if not self.data_root.exists():
            raise FileNotFoundError(f"Data root not found: {self.data_root}")
        
        # Load image paths and labels
        self.samples, self.class_to_idx = self._load_samples()
        self.classes = sorted(self.class_to_idx.keys())
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        if len(self.samples) == 0:
            raise RuntimeError(f"No images found in {self.data_root}")
    
    def _load_samples(self) -> Tuple[List[Tuple[Path, int]], Dict[str, int]]:
        """
        Load all image paths and create class-to-index mapping.
        
        Returns:
            Tuple of (samples, class_to_idx) where:
            - samples: List of (image_path, class_idx) tuples
            - class_to_idx: Dictionary mapping class names to indices
        """
        class_names = []
        
        # Find all class directories
        for item in sorted(self.data_root.iterdir()):
            if item.is_dir():
                class_names.append(item.name)
        
        if len(class_names) == 0:
            raise RuntimeError(f"No class directories found in {self.data_root}")
        
        # Create class-to-index mapping
        class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
        
        # Load all image paths
        samples = []
        for class_name, class_idx in class_to_idx.items():
            class_dir = self.data_root / class_name
            
            for img_path in class_dir.iterdir():
                if img_path.is_file() and img_path.suffix.lower() in self.image_extensions:
                    samples.append((img_path, class_idx))
        
        return samples, class_to_idx
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.samples)
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample by index.
        
        Args:
            index: Index of the sample.
            
        Returns:
            Tuple of (image, label) where:
            - image: Transformed image tensor
            - label: Class index
        """
        img_path, label = self.samples[index]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {e}")
        
        # Apply transform
        if self.transform is not None:
            image = self.transform(image)
        
        return image, label
    
    def get_class_name(self, class_idx: int) -> str:
        """
        Get class name from class index.
        
        Args:
            class_idx: Class index.
            
        Returns:
            Class name.
        """
        if class_idx not in self.idx_to_class:
            raise ValueError(f"Invalid class index: {class_idx}")
        
        return self.idx_to_class[class_idx]
    
    def get_class_index(self, class_name: str) -> int:
        """
        Get class index from class name.
        
        Args:
            class_name: Class name.
            
        Returns:
            Class index.
        """
        if class_name not in self.class_to_idx:
            raise ValueError(f"Unknown class name: {class_name}")
        
        return self.class_to_idx[class_name]
    
    def get_samples_per_class(self) -> Dict[str, int]:
        """
        Get the number of samples per class.
        
        Returns:
            Dictionary mapping class names to sample counts.
        """
        counts = {class_name: 0 for class_name in self.classes}
        
        for _, class_idx in self.samples:
            class_name = self.idx_to_class[class_idx]
            counts[class_name] += 1
        
        return counts
    
    def __repr__(self) -> str:
        """String representation of the dataset."""
        return (f"FaceRecognitionDataset(root={self.data_root}, "
                f"classes={len(self.classes)}, samples={len(self.samples)})")


def create_datasets(config_path: str = "configs/config.yaml") -> Dict[str, FaceRecognitionDataset]:
    """
    Create train, validation, and test datasets from configuration.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Dictionary with 'train', 'val', and 'test' datasets.
    """
    from src.utils.config_loader import Config
    from src.data.augmentations import get_augmentation_from_config
    
    config = Config(config_path)
    
    processed_data_path = Path(config.get("data.processed_data_path"))
    
    # Get transforms
    train_transform = get_augmentation_from_config(config_path, is_training=True)
    val_transform = get_augmentation_from_config(config_path, is_training=False)
    
    # Create datasets
    datasets = {}
    
    # Training dataset
    train_path = processed_data_path / "train"
    if train_path.exists():
        datasets['train'] = FaceRecognitionDataset(
            data_root=str(train_path),
            transform=train_transform
        )
    
    # Validation dataset
    val_path = processed_data_path / "val"
    if val_path.exists():
        datasets['val'] = FaceRecognitionDataset(
            data_root=str(val_path),
            transform=val_transform
        )
    
    # Test dataset
    test_path = processed_data_path / "test"
    if test_path.exists():
        datasets['test'] = FaceRecognitionDataset(
            data_root=str(test_path),
            transform=val_transform  # Use same transform as validation
        )
    
    return datasets


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test Face Recognition Dataset"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/processed/train",
        help="Path to data directory"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Test loading datasets
    if Path(args.config).exists():
        print("Loading datasets from config...")
        datasets = create_datasets(args.config)
        
        for split, dataset in datasets.items():
            print(f"\n{split.upper()} Dataset:")
            print(f"  {dataset}")
            print(f"  Classes: {', '.join(dataset.classes)}")
            print(f"  Samples per class: {dataset.get_samples_per_class()}")
            
            # Test loading a sample
            if len(dataset) > 0:
                img, label = dataset[0]
                print(f"  Sample shape: {img.shape}")
                print(f"  Sample label: {label} ({dataset.get_class_name(label)})")
    else:
        print(f"Config not found: {args.config}")
        print(f"Testing with data root: {args.data_root}")
        
        dataset = FaceRecognitionDataset(data_root=args.data_root)
        print(f"\n{dataset}")
        print(f"Classes: {', '.join(dataset.classes)}")
        print(f"Samples per class: {dataset.get_samples_per_class()}")
