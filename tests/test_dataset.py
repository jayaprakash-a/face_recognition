"""
Unit tests for PyTorch Dataset and DataLoader.

Tests the FaceRecognitionDataset class and DataLoader factory functions.
"""

import pytest
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from torch.utils.data import DataLoader

from src.data.dataset import FaceRecognitionDataset, create_datasets
from src.data.dataloader import (
    create_dataloader,
    create_dataloaders,
    get_dataloader_info
)


@pytest.fixture
def sample_dataset_structure(tmp_path):
    """
    Create a sample dataset structure for testing.
    
    Structure:
        dataset/
        ├── class_a/
        │   ├── img1.jpg
        │   ├── img2.jpg
        │   └── img3.jpg
        ├── class_b/
        │   ├── img1.jpg
        │   └── img2.jpg
        └── class_c/
            └── img1.jpg
    """
    dataset_root = tmp_path / "dataset"
    
    classes = {
        "class_a": 3,
        "class_b": 2,
        "class_c": 1
    }
    
    for class_name, num_images in classes.items():
        class_dir = dataset_root / class_name
        class_dir.mkdir(parents=True)
        
        for i in range(1, num_images + 1):
            # Create a simple RGB image
            img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            img_path = class_dir / f"img{i}.jpg"
            img.save(img_path)
    
    return str(dataset_root)


class TestFaceRecognitionDatasetInit:
    """Test FaceRecognitionDataset initialization."""
    
    def test_init_valid_dataset(self, sample_dataset_structure):
        """Test initialization with valid dataset."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        assert len(dataset) == 6  # 3 + 2 + 1
        assert len(dataset.classes) == 3
        assert set(dataset.classes) == {"class_a", "class_b", "class_c"}
    
    def test_init_nonexistent_path(self):
        """Test initialization with non-existent path."""
        with pytest.raises(FileNotFoundError):
            FaceRecognitionDataset(data_root="nonexistent/path")
    
    def test_init_empty_directory(self, tmp_path):
        """Test initialization with empty directory."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        with pytest.raises(RuntimeError, match="No class directories"):
            FaceRecognitionDataset(data_root=str(empty_dir))
    
    def test_init_no_images(self, tmp_path):
        """Test initialization with class directories but no images."""
        dataset_root = tmp_path / "dataset"
        (dataset_root / "class_a").mkdir(parents=True)
        
        with pytest.raises(RuntimeError, match="No images found"):
            FaceRecognitionDataset(data_root=str(dataset_root))


class TestDatasetLength:
    """Test dataset length functionality."""
    
    def test_len(self, sample_dataset_structure):
        """Test __len__ returns correct number of samples."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        assert len(dataset) == 6
    
    def test_len_after_loading_samples(self, sample_dataset_structure):
        """Test that length is correctly computed."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        # Access samples to ensure they're loaded
        _ = dataset[0]
        
        # Length should remain the same
        assert len(dataset) == 6


class TestDatasetGetItem:
    """Test dataset item access."""
    
    def test_getitem_returns_tuple(self, sample_dataset_structure):
        """Test that __getitem__ returns (image, label) tuple."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        item = dataset[0]
        
        assert isinstance(item, tuple)
        assert len(item) == 2
    
    def test_getitem_image_is_pil(self, sample_dataset_structure):
        """Test that returned image is PIL Image when no transform."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        image, label = dataset[0]
        
        # Without transform, should return PIL Image
        assert isinstance(image, Image.Image)
    
    def test_getitem_label_is_int(self, sample_dataset_structure):
        """Test that label is integer."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        image, label = dataset[0]
        
        assert isinstance(label, int)
        assert 0 <= label < len(dataset.classes)
    
    def test_getitem_with_transform(self, sample_dataset_structure):
        """Test __getitem__ with transform applied."""
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor()
        ])
        
        dataset = FaceRecognitionDataset(
            data_root=sample_dataset_structure,
            transform=transform
        )
        
        image, label = dataset[0]
        
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 112, 112)
    
    def test_getitem_all_indices(self, sample_dataset_structure):
        """Test accessing all valid indices."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        # Should be able to access all indices
        for i in range(len(dataset)):
            image, label = dataset[i]
            assert isinstance(label, int)
    
    def test_getitem_invalid_index(self, sample_dataset_structure):
        """Test that invalid index raises error."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        with pytest.raises(IndexError):
            _ = dataset[len(dataset)]  # One past the end


class TestClassMapping:
    """Test class-to-index mapping."""
    
    def test_class_to_idx_mapping(self, sample_dataset_structure):
        """Test that class_to_idx is created correctly."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        assert len(dataset.class_to_idx) == 3
        assert all(isinstance(idx, int) for idx in dataset.class_to_idx.values())
        assert set(dataset.class_to_idx.values()) == {0, 1, 2}
    
    def test_idx_to_class_mapping(self, sample_dataset_structure):
        """Test that idx_to_class is inverse of class_to_idx."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        for class_name, idx in dataset.class_to_idx.items():
            assert dataset.idx_to_class[idx] == class_name
    
    def test_get_class_name(self, sample_dataset_structure):
        """Test get_class_name method."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        for idx in range(len(dataset.classes)):
            class_name = dataset.get_class_name(idx)
            assert class_name in dataset.classes
    
    def test_get_class_name_invalid_index(self, sample_dataset_structure):
        """Test get_class_name with invalid index."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        with pytest.raises(ValueError):
            dataset.get_class_name(999)
    
    def test_get_class_index(self, sample_dataset_structure):
        """Test get_class_index method."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        for class_name in dataset.classes:
            idx = dataset.get_class_index(class_name)
            assert 0 <= idx < len(dataset.classes)
    
    def test_get_class_index_invalid_name(self, sample_dataset_structure):
        """Test get_class_index with invalid name."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        with pytest.raises(ValueError):
            dataset.get_class_index("nonexistent_class")


class TestSamplesPerClass:
    """Test samples per class functionality."""
    
    def test_get_samples_per_class(self, sample_dataset_structure):
        """Test getting sample counts per class."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        counts = dataset.get_samples_per_class()
        
        assert counts["class_a"] == 3
        assert counts["class_b"] == 2
        assert counts["class_c"] == 1
    
    def test_samples_per_class_total(self, sample_dataset_structure):
        """Test that sum of samples per class equals total."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        counts = dataset.get_samples_per_class()
        total = sum(counts.values())
        
        assert total == len(dataset)


class TestDatasetRepr:
    """Test dataset string representation."""
    
    def test_repr(self, sample_dataset_structure):
        """Test __repr__ produces informative string."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        repr_str = repr(dataset)
        
        assert "FaceRecognitionDataset" in repr_str
        assert "classes=3" in repr_str
        assert "samples=6" in repr_str


class TestDataLoaderCreation:
    """Test DataLoader creation."""
    
    def test_create_dataloader(self, sample_dataset_structure):
        """Test creating a simple DataLoader."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0  # Use 0 for testing
        )
        
        assert isinstance(dataloader, DataLoader)
        assert dataloader.batch_size == 2
    
    def test_create_dataloader_parameters(self, sample_dataset_structure):
        """Test DataLoader with different parameters."""
        dataset = FaceRecognitionDataset(data_root=sample_dataset_structure)
        
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=True
        )
        
        assert dataloader.batch_size == 4
        # Note: DataLoader doesn't expose shuffle attribute
        assert dataloader.num_workers == 0
        assert not dataloader.pin_memory
        assert dataloader.drop_last
    
    def test_dataloader_iteration(self, sample_dataset_structure):
        """Test iterating through DataLoader."""
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor()
        ])
        
        dataset = FaceRecognitionDataset(
            data_root=sample_dataset_structure,
            transform=transform
        )
        
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0
        )
        
        for images, labels in dataloader:
            assert images.shape[0] <= 2  # Batch size
            assert images.shape[1:] == (3, 112, 112)
            assert labels.shape[0] <= 2
            break  # Test first batch only


class TestMultipleDataLoaders:
    """Test creating multiple DataLoaders."""
    
    def test_create_dataloaders(self, tmp_path):
        """Test creating train/val/test DataLoaders."""
        from torchvision import transforms
        
        # Create multiple dataset directories
        splits = ['train', 'val', 'test']
        datasets = {}
        
        for split in splits:
            split_dir = tmp_path / split
            
            # Create a simple dataset
            (split_dir / "class_a").mkdir(parents=True)
            
            img_array = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(split_dir / "class_a" / "img1.jpg")
            
            transform = transforms.ToTensor()
            datasets[split] = FaceRecognitionDataset(
                data_root=str(split_dir),
                transform=transform
            )
        
        dataloaders = create_dataloaders(
            datasets=datasets,
            batch_size=1,
            num_workers=0
        )
        
        assert len(dataloaders) == 3
        assert 'train' in dataloaders
        assert 'val' in dataloaders
        assert 'test' in dataloaders


class TestDataLoaderInfo:
    """Test DataLoader information utilities."""
    
    def test_get_dataloader_info(self, sample_dataset_structure):
        """Test getting DataLoader information."""
        from torchvision import transforms
        
        transform = transforms.ToTensor()
        dataset = FaceRecognitionDataset(
            data_root=sample_dataset_structure,
            transform=transform
        )
        
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=2,
            num_workers=0
        )
        
        info = get_dataloader_info(dataloader)
        
        assert info['num_samples'] == 6
        assert info['batch_size'] == 2
        assert info['num_batches'] == 3  # ceil(6/2)
        assert 'num_classes' in info
        assert info['num_classes'] == 3


class TestBatchShapes:
    """Test batch shapes and consistency."""
    
    def test_batch_shapes_consistent(self, sample_dataset_structure):
        """Test that all batches have consistent shapes."""
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor()
        ])
        
        dataset = FaceRecognitionDataset(
            data_root=sample_dataset_structure,
            transform=transform
        )
        
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            drop_last=False
        )
        
        for images, labels in dataloader:
            # All images should have same shape except channel/height/width
            assert images.shape[1:] == (3, 112, 112)
            assert images.shape[0] == labels.shape[0]
    
    def test_label_consistency(self, sample_dataset_structure):
        """Test that labels are within valid range."""
        from torchvision import transforms
        
        transform = transforms.ToTensor()
        dataset = FaceRecognitionDataset(
            data_root=sample_dataset_structure,
            transform=transform
        )
        
        dataloader = create_dataloader(
            dataset=dataset,
            batch_size=2,
            num_workers=0
        )
        
        num_classes = len(dataset.classes)
        
        for _, labels in dataloader:
            assert labels.min() >= 0
            assert labels.max() < num_classes


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
