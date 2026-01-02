"""
Unit tests for face extraction module.

Tests the FaceExtractor class and batch processing functions.
"""

import pytest
import json
import numpy as np
from PIL import Image
from pathlib import Path

from src.detection.extract_faces import FaceExtractor
from src.detection.face_detector import FaceDetector


@pytest.fixture
def sample_dataset_with_images(tmp_path):
    """
    Create a sample dataset with image files.
    """
    dataset_root = tmp_path / "dataset"
    
    classes = ["person1", "person2"]
    
    for class_name in classes:
        class_dir = dataset_root / class_name
        class_dir.mkdir(parents=True)
        
        # Create 3 sample images per class
        for i in range(3):
            img_array = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            img_path = class_dir / f"image_{i}.jpg"
            img.save(img_path)
    
    return dataset_root


class TestFaceExtractorInit:
    """Test FaceExtractor initialization."""
    
    def test_init_with_detector(self):
        """Test initialization with provided detector."""
        try:
            detector = FaceDetector(device='cpu')
            extractor = FaceExtractor(detector=detector)
            
            assert extractor.detector is detector
            assert extractor.target_size == (112, 112)
            assert extractor.margin == 0.1
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_init_without_detector(self):
        """Test initialization creates detector if not provided."""
        try:
            extractor = FaceExtractor()
            
            assert extractor.detector is not None
            assert isinstance(extractor.detector, FaceDetector)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        try:
            extractor = FaceExtractor(
                target_size=(224, 224),
                margin=0.2,
                save_metadata=False
            )
            
            assert extractor.target_size == (224, 224)
            assert extractor.margin == 0.2
            assert extractor.save_metadata is False
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestExtractFromImage:
    """Test single image extraction."""
    
    def test_extract_returns_dict(self, tmp_path):
        """Test that extract_from_image returns a dictionary."""
        try:
            # Create a test image
            img_array = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img_path = tmp_path / "test.jpg"
            img.save(img_path)
            
            output_dir = tmp_path / "output"
            output_dir.mkdir()
            
            extractor = FaceExtractor()
            result = extractor.extract_from_image(img_path, output_dir)
            
            assert isinstance(result, dict)
            assert 'source' in result
            assert 'num_faces' in result
            assert 'faces' in result
            assert 'status' in result
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_with_prefix(self, tmp_path):
        """Test extraction with filename prefix."""
        try:
            img_array = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img_path = tmp_path / "test.jpg"
            img.save(img_path)
            
            output_dir = tmp_path / "output"
            output_dir.mkdir()
            
            extractor = FaceExtractor()
            result = extractor.extract_from_image(
                img_path, 
                output_dir, 
                prefix="person1"
            )
            
            # Check that saved faces use the prefix
            for face_info in result['faces']:
                assert face_info['filename'].startswith("person1_")
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_error_handling(self, tmp_path):
        """Test error handling for invalid images."""
        try:
            # Create an empty file (invalid image)
            invalid_img = tmp_path / "invalid.jpg"
            invalid_img.write_text("not an image")
            
            output_dir = tmp_path / "output"
            output_dir.mkdir()
            
            extractor = FaceExtractor()
            result = extractor.extract_from_image(invalid_img, output_dir)
            
            assert result['status'] == 'error'
            assert 'error' in result
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestExtractFromDirectory:
    """Test directory extraction."""
    
    def test_extract_from_directory(self, sample_dataset_with_images, tmp_path):
        """Test extracting faces from a directory."""
        try:
            input_dir = sample_dataset_with_images / "person1"
            output_dir = tmp_path / "output"
            
            extractor = FaceExtractor()
            stats = extractor.extract_from_directory(
                input_dir, 
                output_dir, 
                verbose=False
            )
            
            assert isinstance(stats, dict)
            assert stats['total_images'] == 3
            assert 'total_faces_extracted' in stats
            assert 'successful' in stats
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_creates_output_dir(self, sample_dataset_with_images, tmp_path):
        """Test that output directory is created if it doesn't exist."""
        try:
            input_dir = sample_dataset_with_images / "person1"
            output_dir = tmp_path / "new_output"
            
            assert not output_dir.exists()
            
            extractor = FaceExtractor()
            extractor.extract_from_directory(input_dir, output_dir, verbose=False)
            
            assert output_dir.exists()
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_saves_metadata(self, sample_dataset_with_images, tmp_path):
        """Test that metadata is saved."""
        try:
            input_dir = sample_dataset_with_images / "person1"
            output_dir = tmp_path / "output"
            
            extractor = FaceExtractor(save_metadata=True)
            extractor.extract_from_directory(input_dir, output_dir, verbose=False)
            
            metadata_path = output_dir / 'extraction_metadata.json'
            assert metadata_path.exists()
            
            # Verify metadata content
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            assert 'total_images' in metadata
            assert 'results' in metadata
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestExtractDataset:
    """Test full dataset extraction."""
    
    def test_extract_dataset(self, sample_dataset_with_images, tmp_path):
        """Test extracting faces from entire dataset."""
        try:
            output_root = tmp_path / "output"
            
            extractor = FaceExtractor()
            all_stats = extractor.extract_dataset(
                sample_dataset_with_images,
                output_root,
                verbose=False
            )
            
            assert isinstance(all_stats, dict)
            assert len(all_stats) == 2  # Two classes
            assert 'person1' in all_stats
            assert 'person2' in all_stats
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_dataset_creates_class_dirs(self, sample_dataset_with_images, tmp_path):
        """Test that class directories are created in output."""
        try:
            output_root = tmp_path / "output"
            
            extractor = FaceExtractor()
            extractor.extract_dataset(
                sample_dataset_with_images,
                output_root,
                verbose=False
            )
            
            assert (output_root / "person1").exists()
            assert (output_root / "person2").exists()
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_dataset_saves_summary(self, sample_dataset_with_images, tmp_path):
        """Test that extraction summary is saved."""
        try:
            output_root = tmp_path / "output"
            
            extractor = FaceExtractor(save_metadata=True)
            extractor.extract_dataset(
                sample_dataset_with_images,
                output_root,
                verbose=False
            )
            
            summary_path = output_root / 'extraction_summary.json'
            assert summary_path.exists()
            
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            
            assert 'total_classes' in summary
            assert summary['total_classes'] == 2
            assert 'per_class_stats' in summary
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_extract_dataset_no_classes(self, tmp_path):
        """Test error when no class directories found."""
        try:
            empty_dir = tmp_path / "empty"
            empty_dir.mkdir()
            
            output_dir = tmp_path / "output"
            
            extractor = FaceExtractor()
            
            with pytest.raises(ValueError, match="No class directories"):
                extractor.extract_dataset(empty_dir, output_dir, verbose=False)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestStatisticsAccuracy:
    """Test accuracy of extraction statistics."""
    
    def test_statistics_counts(self, sample_dataset_with_images, tmp_path):
        """Test that statistics counts are accurate."""
        try:
            input_dir = sample_dataset_with_images / "person1"
            output_dir = tmp_path / "output"
            
            extractor = FaceExtractor()
            stats = extractor.extract_from_directory(
                input_dir,
                output_dir,
                verbose=False
            )
            
            # Verify counts add up
            assert stats['total_images'] == stats['successful'] + stats['failed']
            
            # All results should be accounted for
            assert len(stats['results']) == stats['total_images']
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
