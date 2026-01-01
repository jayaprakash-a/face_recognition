"""
DataLoader factory for face recognition training.

This module provides utilities to create DataLoaders with appropriate
settings for training, validation, and testing.
"""

from typing import Dict, Optional
import torch
from torch.utils.data import DataLoader, Dataset


def create_dataloader(dataset: Dataset,
                     batch_size: int = 32,
                     shuffle: bool = True,
                     num_workers: int = 4,
                     pin_memory: bool = True,
                     drop_last: bool = False) -> DataLoader:
    """
    Create a DataLoader for a dataset.
    
    Args:
        dataset: PyTorch Dataset.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle the data.
        num_workers: Number of worker processes for data loading.
        pin_memory: Whether to pin memory for faster GPU transfer.
        drop_last: Whether to drop the last incomplete batch.
        
    Returns:
        Configured DataLoader.
    """
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )


def create_dataloaders(datasets: Dict[str, Dataset],
                      batch_size: int = 32,
                      num_workers: int = 4,
                      pin_memory: bool = True) -> Dict[str, DataLoader]:
    """
    Create DataLoaders for train, validation, and test datasets.
    
    Args:
        datasets: Dictionary of datasets by split name.
        batch_size: Batch size for training.
        num_workers: Number of worker processes.
        pin_memory: Whether to pin memory.
        
    Returns:
        Dictionary of DataLoaders by split name.
    """
    dataloaders = {}
    
    for split, dataset in datasets.items():
        # Training requires shuffling and drop_last
        is_train = (split == 'train')
        
        dataloaders[split] = create_dataloader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=is_train
        )
    
    return dataloaders


def create_dataloaders_from_config(config_path: str = "configs/config.yaml") -> Dict[str, DataLoader]:
    """
    Create DataLoaders using configuration file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Dictionary of DataLoaders.
    """
    from src.utils.config_loader import Config
    from src.data.dataset import create_datasets
    
    config = Config(config_path)
    
    # Create datasets
    datasets = create_datasets(config_path)
    
    # Get DataLoader settings from config
    batch_size = config.get("training.batch_size")
    num_workers = config.get("device.num_workers")
    pin_memory = config.get("device.pin_memory")
    
    # Create DataLoaders
    dataloaders = create_dataloaders(
        datasets=datasets,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return dataloaders


def get_dataloader_info(dataloader: DataLoader) -> Dict[str, any]:
    """
    Get information about a DataLoader.
    
    Args:
        dataloader: PyTorch DataLoader.
        
    Returns:
        Dictionary with DataLoader information.
    """
    dataset = dataloader.dataset
    
    info = {
        'num_samples': len(dataset),
        'batch_size': dataloader.batch_size,
        'num_batches': len(dataloader),
        'num_workers': dataloader.num_workers,
        'pin_memory': dataloader.pin_memory,
        'drop_last': dataloader.drop_last,
    }
    
    # Add dataset-specific info if available
    if hasattr(dataset, 'classes'):
        info['num_classes'] = len(dataset.classes)
        info['classes'] = dataset.classes
    
    return info


def print_dataloader_summary(dataloaders: Dict[str, DataLoader]) -> None:
    """
    Print a summary of DataLoaders.
    
    Args:
        dataloaders: Dictionary of DataLoaders.
    """
    print("=" * 70)
    print("DATALOADER SUMMARY")
    print("=" * 70)
    
    for split, dataloader in dataloaders.items():
        info = get_dataloader_info(dataloader)
        
        print(f"\n{split.upper()}:")
        print(f"  Samples:     {info['num_samples']}")
        print(f"  Batches:     {info['num_batches']}")
        print(f"  Batch size:  {info['batch_size']}")
        print(f"  Workers:     {info['num_workers']}")
        print(f"  Pin memory:  {info['pin_memory']}")
        print(f"  Drop last:   {info['drop_last']}")
        
        if 'num_classes' in info:
            print(f"  Classes:     {info['num_classes']}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test DataLoader creation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    try:
        print("Creating DataLoaders from config...")
        dataloaders = create_dataloaders_from_config(args.config)
        
        print_dataloader_summary(dataloaders)
        
        # Test iterating through a batch
        if 'train' in dataloaders:
            print("\nTesting batch iteration...")
            train_loader = dataloaders['train']
            
            for images, labels in train_loader:
                print(f"  Batch images shape: {images.shape}")
                print(f"  Batch labels shape: {labels.shape}")
                print(f"  Label range: [{labels.min()}, {labels.max()}]")
                break  # Only test first batch
        
        print("\n✅ DataLoaders created successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
