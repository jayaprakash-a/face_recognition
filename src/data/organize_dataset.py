"""
Dataset organization module.

This module provides utilities to organize raw face images into a structured
format suitable for training, validation, and testing.
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random
from collections import defaultdict


class DatasetOrganizer:
    """
    Organize face recognition dataset into train/val/test splits.
    
    Expected input structure:
        data/raw/
        ├── person1/
        │   ├── img1.jpg
        │   ├── img2.jpg
        │   └── ...
        ├── person2/
        │   └── ...
        └── unknown/  # Noisy samples
            └── ...
    
    Output structure:
        data/processed/
        ├── train/
        │   ├── person1/
        │   ├── person2/
        │   └── ...
        ├── val/
        │   └── ...
        └── test/
            └── ...
    """
    
    def __init__(self, 
                 raw_data_path: str = "data/raw",
                 processed_data_path: str = "data/processed",
                 train_split: float = 0.7,
                 val_split: float = 0.15,
                 test_split: float = 0.15,
                 seed: int = 42):
        """
        Initialize dataset organizer.
        
        Args:
            raw_data_path: Path to raw dataset directory.
            processed_data_path: Path to output processed dataset.
            train_split: Fraction of data for training (0-1).
            val_split: Fraction of data for validation (0-1).
            test_split: Fraction of data for testing (0-1).
            seed: Random seed for reproducibility.
            
        Raises:
            ValueError: If splits don't sum to 1.0.
        """
        self.raw_data_path = Path(raw_data_path)
        self.processed_data_path = Path(processed_data_path)
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.seed = seed
        
        # Validate splits
        total = train_split + val_split + test_split
        if not abs(total - 1.0) < 0.01:
            raise ValueError(
                f"Splits must sum to 1.0, got {total:.2f}"
            )
        
        random.seed(self.seed)
    
    def get_class_names(self) -> List[str]:
        """
        Get list of class names (person names) from raw data.
        
        Returns:
            List of directory names (class names).
        """
        if not self.raw_data_path.exists():
            raise FileNotFoundError(
                f"Raw data path not found: {self.raw_data_path}"
            )
        
        class_names = []
        for item in self.raw_data_path.iterdir():
            if item.is_dir():
                class_names.append(item.name)
        
        return sorted(class_names)
    
    def get_images_for_class(self, class_name: str) -> List[Path]:
        """
        Get all image files for a specific class.
        
        Args:
            class_name: Name of the class (person).
            
        Returns:
            List of image file paths.
        """
        class_path = self.raw_data_path / class_name
        
        if not class_path.exists():
            raise FileNotFoundError(f"Class directory not found: {class_path}")
        
        # Supported image extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        images = []
        for file_path in class_path.iterdir():
            if file_path.suffix.lower() in image_extensions:
                images.append(file_path)
        
        return sorted(images)
    
    def split_images(self, images: List[Path]) -> Tuple[List[Path], List[Path], List[Path]]:
        """
        Split images into train, validation, and test sets.
        
        Args:
            images: List of image paths.
            
        Returns:
            Tuple of (train_images, val_images, test_images).
        """
        # Use a local Random instance to ensure reproducibility
        # This prevents global random state from affecting splits
        rng = random.Random(self.seed)
        
        # Shuffle images
        images_copy = images.copy()
        rng.shuffle(images_copy)
        
        n_total = len(images_copy)
        n_train = int(n_total * self.train_split)
        n_val = int(n_total * self.val_split)
        
        train_images = images_copy[:n_train]
        val_images = images_copy[n_train:n_train + n_val]
        test_images = images_copy[n_train + n_val:]
        
        return train_images, val_images, test_images
    
    def create_output_structure(self) -> None:
        """Create output directory structure for train/val/test splits."""
        splits = ['train', 'val', 'test']
        
        for split in splits:
            split_path = self.processed_data_path / split
            split_path.mkdir(parents=True, exist_ok=True)
    
    def copy_images(self, 
                   images: List[Path], 
                   class_name: str, 
                   split: str) -> int:
        """
        Copy images to the appropriate split directory.
        
        Args:
            images: List of image paths to copy.
            class_name: Name of the class.
            split: Split name ('train', 'val', or 'test').
            
        Returns:
            Number of images copied.
        """
        # Create class directory in split
        output_dir = self.processed_data_path / split / class_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        copied = 0
        for img_path in images:
            # Preserve original filename
            dest_path = output_dir / img_path.name
            
            try:
                shutil.copy2(img_path, dest_path)
                copied += 1
            except Exception as e:
                print(f"Warning: Failed to copy {img_path}: {e}")
        
        return copied
    
    def organize(self, verbose: bool = True) -> Dict[str, Dict[str, int]]:
        """
        Organize the entire dataset into train/val/test splits.
        
        Args:
            verbose: Whether to print progress information.
            
        Returns:
            Dictionary with statistics about the organization.
            Format: {
                'person1': {'train': 10, 'val': 3, 'test': 2},
                'person2': {...},
                ...
            }
        """
        if verbose:
            print(f"Organizing dataset from {self.raw_data_path}")
            print(f"Output directory: {self.processed_data_path}")
            print(f"Splits - Train: {self.train_split:.1%}, "
                  f"Val: {self.val_split:.1%}, Test: {self.test_split:.1%}")
            print("=" * 60)
        
        # Create output structure
        self.create_output_structure()
        
        # Get all classes
        class_names = self.get_class_names()
        
        if verbose:
            print(f"Found {len(class_names)} classes: {', '.join(class_names)}")
            print("=" * 60)
        
        # Statistics
        stats = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0})
        
        # Process each class
        for class_name in class_names:
            if verbose:
                print(f"\nProcessing class: {class_name}")
            
            # Get images for this class
            images = self.get_images_for_class(class_name)
            
            if verbose:
                print(f"  Found {len(images)} images")
            
            if len(images) == 0:
                print(f"  Warning: No images found for {class_name}")
                continue
            
            # Split images
            train_imgs, val_imgs, test_imgs = self.split_images(images)
            
            # Copy images to respective directories
            n_train = self.copy_images(train_imgs, class_name, 'train')
            n_val = self.copy_images(val_imgs, class_name, 'val')
            n_test = self.copy_images(test_imgs, class_name, 'test')
            
            # Update statistics
            stats[class_name] = {
                'train': n_train,
                'val': n_val,
                'test': n_test
            }
            
            if verbose:
                print(f"  Split: Train={n_train}, Val={n_val}, Test={n_test}")
        
        if verbose:
            print("\n" + "=" * 60)
            print("✅ Dataset organization complete!")
        
        return dict(stats)
    
    def get_summary(self, stats: Dict[str, Dict[str, int]]) -> Dict[str, int]:
        """
        Generate summary statistics.
        
        Args:
            stats: Statistics dictionary from organize().
            
        Returns:
            Summary with total counts per split.
        """
        summary = {'train': 0, 'val': 0, 'test': 0, 'total_classes': 0}
        
        for class_name, class_stats in stats.items():
            summary['train'] += class_stats['train']
            summary['val'] += class_stats['val']
            summary['test'] += class_stats['test']
            summary['total_classes'] += 1
        
        summary['total_images'] = (
            summary['train'] + summary['val'] + summary['test']
        )
        
        return summary


def organize_dataset(config_path: str = "configs/config.yaml",
                    verbose: bool = True) -> Dict[str, Dict[str, int]]:
    """
    Convenience function to organize dataset using configuration file.
    
    Args:
        config_path: Path to configuration file.
        verbose: Whether to print progress.
        
    Returns:
        Statistics dictionary.
    """
    from src.utils.config_loader import Config
    
    config = Config(config_path)
    
    organizer = DatasetOrganizer(
        raw_data_path=config.get("data.raw_data_path"),
        processed_data_path=config.get("data.processed_data_path"),
        train_split=config.get("data.train_split"),
        val_split=config.get("data.val_split"),
        test_split=config.get("data.test_split"),
        seed=config.get("seed", default=42)
    )
    
    return organizer.organize(verbose=verbose)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Organize face recognition dataset"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output"
    )
    
    args = parser.parse_args()
    
    stats = organize_dataset(args.config, verbose=not args.quiet)
    
    # Print summary
    organizer = DatasetOrganizer()
    summary = organizer.get_summary(stats)
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total Classes: {summary['total_classes']}")
    print(f"Total Images:  {summary['total_images']}")
    print(f"  - Training:   {summary['train']}")
    print(f"  - Validation: {summary['val']}")
    print(f"  - Testing:    {summary['test']}")
    print("=" * 60)
