"""
Dataset statistics module.

This module provides utilities to compute and display statistics
about the organized face recognition dataset.
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import json


class DatasetStatistics:
    """
    Compute and display statistics for face recognition dataset.
    """
    
    def __init__(self, dataset_path: str = "data/processed"):
        """
        Initialize dataset statistics calculator.
        
        Args:
            dataset_path: Path to processed dataset directory.
        """
        self.dataset_path = Path(dataset_path)
        
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset path not found: {self.dataset_path}"
            )
    
    def count_images_in_directory(self, directory: Path) -> int:
        """
        Count images in a directory.
        
        Args:
            directory: Path to directory.
            
        Returns:
            Number of image files.
        """
        if not directory.exists():
            return 0
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        count = 0
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in image_extensions:
                count += 1
        
        return count
    
    def get_class_statistics(self, split: str) -> Dict[str, int]:
        """
        Get per-class image counts for a specific split.
        
        Args:
            split: Split name ('train', 'val', or 'test').
            
        Returns:
            Dictionary mapping class names to image counts.
        """
        split_path = self.dataset_path / split
        
        if not split_path.exists():
            return {}
        
        class_stats = {}
        
        for class_dir in split_path.iterdir():
            if class_dir.is_dir():
                count = self.count_images_in_directory(class_dir)
                class_stats[class_dir.name] = count
        
        return class_stats
    
    def compute_all_statistics(self) -> Dict[str, any]:
        """
        Compute comprehensive statistics for entire dataset.
        
        Returns:
            Dictionary with detailed statistics.
        """
        stats = {
            'splits': {},
            'per_class': defaultdict(dict),
            'summary': {}
        }
        
        splits = ['train', 'val', 'test']
        total_images = 0
        all_classes = set()
        
        # Compute per-split statistics
        for split in splits:
            class_stats = self.get_class_statistics(split)
            stats['splits'][split] = {
                'total_images': sum(class_stats.values()),
                'num_classes': len(class_stats),
                'per_class': class_stats
            }
            
            # Aggregate per-class statistics
            for class_name, count in class_stats.items():
                stats['per_class'][class_name][split] = count
                all_classes.add(class_name)
            
            total_images += stats['splits'][split]['total_images']
        
        # Compute summary statistics
        stats['summary'] = {
            'total_images': total_images,
            'total_classes': len(all_classes),
            'train_images': stats['splits'].get('train', {}).get('total_images', 0),
            'val_images': stats['splits'].get('val', {}).get('total_images', 0),
            'test_images': stats['splits'].get('test', {}).get('total_images', 0),
        }
        
        # Compute split ratios
        if total_images > 0:
            stats['summary']['train_ratio'] = (
                stats['summary']['train_images'] / total_images
            )
            stats['summary']['val_ratio'] = (
                stats['summary']['val_images'] / total_images
            )
            stats['summary']['test_ratio'] = (
                stats['summary']['test_images'] / total_images
            )
        
        return dict(stats)
    
    def print_statistics(self, stats: Dict = None) -> None:
        """
        Print formatted statistics to console.
        
        Args:
            stats: Statistics dictionary (computed if not provided).
        """
        if stats is None:
            stats = self.compute_all_statistics()
        
        print("=" * 70)
        print("DATASET STATISTICS")
        print("=" * 70)
        
        # Summary
        summary = stats['summary']
        print("\n📊 SUMMARY")
        print("-" * 70)
        print(f"Total Classes:  {summary['total_classes']}")
        print(f"Total Images:   {summary['total_images']}")
        print()
        print(f"Training:       {summary['train_images']:5d} images "
              f"({summary.get('train_ratio', 0):.1%})")
        print(f"Validation:     {summary['val_images']:5d} images "
              f"({summary.get('val_ratio', 0):.1%})")
        print(f"Testing:        {summary['test_images']:5d} images "
              f"({summary.get('test_ratio', 0):.1%})")
        
        # Per-class breakdown
        print("\n📁 PER-CLASS BREAKDOWN")
        print("-" * 70)
        print(f"{'Class':<20} {'Train':>10} {'Val':>10} {'Test':>10} {'Total':>10}")
        print("-" * 70)
        
        per_class = stats['per_class']
        for class_name in sorted(per_class.keys()):
            class_stats = per_class[class_name]
            train = class_stats.get('train', 0)
            val = class_stats.get('val', 0)
            test = class_stats.get('test', 0)
            total = train + val + test
            
            print(f"{class_name:<20} {train:>10} {val:>10} {test:>10} {total:>10}")
        
        # Per-split details
        print("\n📂 SPLIT DETAILS")
        print("-" * 70)
        
        for split in ['train', 'val', 'test']:
            if split in stats['splits']:
                split_stats = stats['splits'][split]
                print(f"\n{split.upper()}:")
                print(f"  Total Images: {split_stats['total_images']}")
                print(f"  Classes: {split_stats['num_classes']}")
                
                # Show distribution
                if split_stats['per_class']:
                    counts = list(split_stats['per_class'].values())
                    print(f"  Min images per class: {min(counts)}")
                    print(f"  Max images per class: {max(counts)}")
                    print(f"  Avg images per class: {sum(counts) / len(counts):.1f}")
        
        print("\n" + "=" * 70)
    
    def save_statistics(self, output_path: str = "logs/dataset_stats.json") -> None:
        """
        Save statistics to JSON file.
        
        Args:
            output_path: Path to output JSON file.
        """
        stats = self.compute_all_statistics()
        
        # Create output directory if needed
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"✅ Statistics saved to {output_path}")
    
    def check_class_balance(self, threshold: float = 0.5) -> List[str]:
        """
        Check for class imbalance issues.
        
        Args:
            threshold: Threshold for imbalance warning (0-1).
                      Warns if min/max ratio is below threshold.
        
        Returns:
            List of warnings about class imbalance.
        """
        stats = self.compute_all_statistics()
        warnings = []
        
        for split in ['train', 'val', 'test']:
            if split not in stats['splits']:
                continue
            
            per_class = stats['splits'][split]['per_class']
            
            if not per_class or len(per_class) < 2:
                continue
            
            counts = list(per_class.values())
            min_count = min(counts)
            max_count = max(counts)
            
            if max_count == 0:
                continue
            
            ratio = min_count / max_count
            
            if ratio < threshold:
                warnings.append(
                    f"⚠️  {split.upper()}: Class imbalance detected "
                    f"(min={min_count}, max={max_count}, ratio={ratio:.2f})"
                )
        
        return warnings


def compute_dataset_stats(dataset_path: str = "data/processed",
                         save: bool = False,
                         output_path: str = "logs/dataset_stats.json") -> Dict:
    """
    Convenience function to compute and display dataset statistics.
    
    Args:
        dataset_path: Path to processed dataset.
        save: Whether to save statistics to file.
        output_path: Path to save statistics JSON.
        
    Returns:
        Statistics dictionary.
    """
    calc = DatasetStatistics(dataset_path)
    stats = calc.compute_all_statistics()
    
    calc.print_statistics(stats)
    
    # Check for class imbalance
    warnings = calc.check_class_balance()
    if warnings:
        print("\n⚠️  WARNINGS")
        print("-" * 70)
        for warning in warnings:
            print(warning)
        print()
    
    if save:
        calc.save_statistics(output_path)
    
    return stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Compute dataset statistics"
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="data/processed",
        help="Path to processed dataset directory"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save statistics to JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="logs/dataset_stats.json",
        help="Output path for statistics JSON"
    )
    
    args = parser.parse_args()
    
    compute_dataset_stats(
        dataset_path=args.dataset_path,
        save=args.save,
        output_path=args.output
    )
