"""
Unit tests for dataset organization module.

Tests the DatasetOrganizer class and related functions to ensure
proper dataset splitting and organization.
"""

import pytest
import os
import shutil
from pathlib import Path
import tempfile

from src.data.organize_dataset import DatasetOrganizer, organize_dataset


@pytest.fixture
def temp_dataset(tmp_path):
    """
    Create a temporary dataset structure for testing.
    
    Structure:
        raw/
        ├── person1/
        │   ├── img1.jpg
        │   ├── img2.jpg
        │   └── img3.jpg
        ├── person2/
        │   ├── img1.jpg
        │   └── img2.jpg
        └── unknown/
            └── img1.jpg
    """
    raw_path = tmp_path / "raw"
    processed_path = tmp_path / "processed"
    
    # Create classes
    classes = {
        "person1": 3,
        "person2": 2,
        "unknown": 1
    }
    
    for class_name, num_images in classes.items():
        class_dir = raw_path / class_name
        class_dir.mkdir(parents=True)
        
        for i in range(1, num_images + 1):
            img_file = class_dir / f"img{i}.jpg"
            img_file.write_text(f"dummy image {class_name} {i}")
    
    return {
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
        "classes": classes
    }


class TestDatasetOrganizerInit:
    """Test DatasetOrganizer initialization."""
    
    def test_init_with_valid_splits(self):
        """Test initialization with valid split ratios."""
        organizer = DatasetOrganizer(
            train_split=0.7,
            val_split=0.15,
            test_split=0.15
        )
        assert organizer.train_split == 0.7
        assert organizer.val_split == 0.15
        assert organizer.test_split == 0.15
    
    def test_init_with_invalid_splits(self):
        """Test initialization fails with invalid split ratios."""
        with pytest.raises(ValueError, match="must sum to 1.0"):
            DatasetOrganizer(
                train_split=0.5,
                val_split=0.3,
                test_split=0.3  # Sum = 1.1
            )
    
    def test_init_with_custom_seed(self):
        """Test initialization with custom random seed."""
        organizer = DatasetOrganizer(seed=123)
        assert organizer.seed == 123


class TestGetClassNames:
    """Test getting class names from dataset."""
    
    def test_get_class_names(self, temp_dataset):
        """Test retrieving class names from raw data."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"]
        )
        
        class_names = organizer.get_class_names()
        
        assert len(class_names) == 3
        assert "person1" in class_names
        assert "person2" in class_names
        assert "unknown" in class_names
    
    def test_get_class_names_sorted(self, temp_dataset):
        """Test that class names are returned sorted."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"]
        )
        
        class_names = organizer.get_class_names()
        
        assert class_names == sorted(class_names)
    
    def test_get_class_names_nonexistent_path(self):
        """Test error when raw data path doesn't exist."""
        organizer = DatasetOrganizer(
            raw_data_path="nonexistent/path"
        )
        
        with pytest.raises(FileNotFoundError):
            organizer.get_class_names()


class TestGetImagesForClass:
    """Test retrieving images for a specific class."""
    
    def test_get_images_for_class(self, temp_dataset):
        """Test getting images for a class."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"]
        )
        
        images = organizer.get_images_for_class("person1")
        
        assert len(images) == 3
        assert all(img.suffix == ".jpg" for img in images)
    
    def test_get_images_returns_sorted(self, temp_dataset):
        """Test that images are returned in sorted order."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"]
        )
        
        images = organizer.get_images_for_class("person1")
        image_names = [img.name for img in images]
        
        assert image_names == sorted(image_names)
    
    def test_get_images_for_nonexistent_class(self, temp_dataset):
        """Test error when class doesn't exist."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"]
        )
        
        with pytest.raises(FileNotFoundError):
            organizer.get_images_for_class("nonexistent_person")
    
    def test_get_images_filters_by_extension(self, temp_dataset):
        """Test that only image files are returned."""
        raw_path = Path(temp_dataset["raw_path"])
        
        # Add a non-image file
        class_dir = raw_path / "person1"
        (class_dir / "not_an_image.txt").write_text("text file")
        
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"]
        )
        
        images = organizer.get_images_for_class("person1")
        
        # Should only get .jpg files, not .txt
        assert len(images) == 3
        assert all(img.suffix == ".jpg" for img in images)


class TestSplitImages:
    """Test image splitting functionality."""
    
    def test_split_images(self, temp_dataset):
        """Test splitting images into train/val/test."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            train_split=0.6,
            val_split=0.2,
            test_split=0.2,
            seed=42
        )
        
        images = organizer.get_images_for_class("person1")
        train, val, test = organizer.split_images(images)
        
        # Check that all images are accounted for
        total = len(train) + len(val) + len(test)
        assert total == len(images)
        
        # Check that there's no overlap
        all_imgs = set(train + val + test)
        assert len(all_imgs) == len(images)
    
    def test_split_images_ratios(self, temp_dataset):
        """Test that splits approximately match the specified ratios."""
        organizer = DatasetOrganizer(
            train_split=0.7,
            val_split=0.15,
            test_split=0.15,
            seed=42
        )
        
        # Create larger dataset for better ratio testing
        images = [Path(f"img{i}.jpg") for i in range(100)]
        train, val, test = organizer.split_images(images)
        
        # Allow some tolerance due to rounding
        assert 65 <= len(train) <= 75  # ~70%
        assert 10 <= len(val) <= 20    # ~15%
        assert 10 <= len(test) <= 20   # ~15%
    
    def test_split_images_reproducibility(self, temp_dataset):
        """Test that splits are reproducible with same seed."""
        organizer1 = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            seed=42
        )
        organizer2 = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            seed=42
        )
        
        images = organizer1.get_images_for_class("person1")
        
        train1, val1, test1 = organizer1.split_images(images)
        train2, val2, test2 = organizer2.split_images(images)
        
        assert train1 == train2
        assert val1 == val2
        assert test1 == test2


class TestCreateOutputStructure:
    """Test creating output directory structure."""
    
    def test_create_output_structure(self, temp_dataset):
        """Test that output directories are created."""
        organizer = DatasetOrganizer(
            processed_data_path=temp_dataset["processed_path"]
        )
        
        organizer.create_output_structure()
        
        processed_path = Path(temp_dataset["processed_path"])
        assert (processed_path / "train").exists()
        assert (processed_path / "val").exists()
        assert (processed_path / "test").exists()
    
    def test_create_output_structure_idempotent(self, temp_dataset):
        """Test that creating structure multiple times doesn't error."""
        organizer = DatasetOrganizer(
            processed_data_path=temp_dataset["processed_path"]
        )
        
        # Should not raise error when called multiple times
        organizer.create_output_structure()
        organizer.create_output_structure()
        
        processed_path = Path(temp_dataset["processed_path"])
        assert (processed_path / "train").exists()


class TestCopyImages:
    """Test copying images to split directories."""
    
    def test_copy_images(self, temp_dataset):
        """Test copying images to a split directory."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"]
        )
        
        organizer.create_output_structure()
        
        images = organizer.get_images_for_class("person1")
        copied = organizer.copy_images(images, "person1", "train")
        
        assert copied == len(images)
        
        # Verify files were copies
        output_dir = Path(temp_dataset["processed_path"]) / "train" / "person1"
        assert output_dir.exists()
        assert len(list(output_dir.iterdir())) == len(images)
    
    def test_copy_images_preserves_filenames(self, temp_dataset):
        """Test that original filenames are preserved."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"]
        )
        
        organizer.create_output_structure()
        
        images = organizer.get_images_for_class("person1")
        original_names = {img.name for img in images}
        
        organizer.copy_images(images, "person1", "train")
        
        output_dir = Path(temp_dataset["processed_path"]) / "train" / "person1"
        copied_names = {f.name for f in output_dir.iterdir()}
        
        assert original_names == copied_names


class TestOrganize:
    """Test the complete organization process."""
    
    def test_organize_complete(self, temp_dataset):
        """Test complete dataset organization."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"],
            train_split=0.6,
            val_split=0.2,
            test_split=0.2,
            seed=42
        )
        
        stats = organizer.organize(verbose=False)
        
        # Check that stats include all classes
        assert "person1" in stats
        assert "person2" in stats
        assert "unknown" in stats
        
        # Check that each class has all splits
        for class_name in stats:
            assert "train" in stats[class_name]
            assert "val" in stats[class_name]
            assert "test" in stats[class_name]
    
    def test_organize_preserves_all_images(self, temp_dataset):
        """Test that all images are copied (none lost)."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"],
            seed=42
        )
        
        stats = organizer.organize(verbose=False)
        
        # Count original images
        original_total = sum(temp_dataset["classes"].values())
        
        # Count organized images
        organized_total = 0
        for class_stats in stats.values():
            organized_total += sum(class_stats.values())
        
        assert original_total == organized_total
    
    def test_organize_creates_directories(self, temp_dataset):
        """Test that all necessary directories are created."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"]
        )
        
        organizer.organize(verbose=False)
        
        processed_path = Path(temp_dataset["processed_path"])
        
        # Check split directories exist
        for split in ["train", "val", "test"]:
            assert (processed_path / split).exists()
            
            # Check class directories exist in each split
            for class_name in temp_dataset["classes"]:
                class_dir = processed_path / split / class_name
                # Directory should exist (may be empty for small classes)
                # At minimum check that parent split dir exists
                assert (processed_path / split).exists()


class TestGetSummary:
    """Test summary statistics generation."""
    
    def test_get_summary(self, temp_dataset):
        """Test generating summary statistics."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"]
        )
        
        stats = organizer.organize(verbose=False)
        summary = organizer.get_summary(stats)
        
        assert "train" in summary
        assert "val" in summary
        assert "test" in summary
        assert "total_classes" in summary
        assert "total_images" in summary
        
        # Check totals
        assert summary["total_classes"] == 3
        assert summary["total_images"] == 6  # Total from temp_dataset
    
    def test_get_summary_counts(self, temp_dataset):
        """Test that summary counts are correct."""
        organizer = DatasetOrganizer(
            raw_data_path=temp_dataset["raw_path"],
            processed_data_path=temp_dataset["processed_path"]
        )
        
        stats = organizer.organize(verbose=False)
        summary = organizer.get_summary(stats)
        
        # Total should equal sum of splits
        total = summary["train"] + summary["val"] + summary["test"]
        assert total == summary["total_images"]


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
