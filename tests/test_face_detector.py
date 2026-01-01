"""
Unit tests for face detection module.

Tests the FaceDetector class, BoundingBox, and related functions.
"""

import pytest
import numpy as np
from PIL import Image
import torch

from src.detection.face_detector import (
    BoundingBox,
    FaceDetector
)


@pytest.fixture
def sample_bbox():
    """Create a sample bounding box for testing."""
    return BoundingBox(x1=10, y1=20, x2=110, y2=120, confidence=0.95)


@pytest.fixture
def sample_image():
    """Create a sample RGB image."""
    img_array = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    return Image.fromarray(img_array)


class TestBoundingBox:
    """Test BoundingBox class."""
    
    def test_init(self):
        """Test BoundingBox initialization."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120, confidence=0.95)
        
        assert bbox.x1 == 10.0
        assert bbox.y1 == 20.0
        assert bbox.x2 == 110.0
        assert bbox.y2 == 120.0
        assert bbox.confidence == 0.95
    
    def test_width(self, sample_bbox):
        """Test width property."""
        assert sample_bbox.width == 100.0
    
    def test_height(self, sample_bbox):
        """Test height property."""
        assert sample_bbox.height == 100.0
    
    def test_area(self, sample_bbox):
        """Test area property."""
        assert sample_bbox.area == 10000.0
    
    def test_center(self, sample_bbox):
        """Test center property."""
        center = sample_bbox.center
        assert center == (60.0, 70.0)
    
    def test_to_list(self, sample_bbox):
        """Test conversion to list."""
        bbox_list = sample_bbox.to_list()
        assert bbox_list == [10.0, 20.0, 110.0, 120.0]
    
    def test_to_dict(self, sample_bbox):
        """Test conversion to dictionary."""
        bbox_dict = sample_bbox.to_dict()
        
        assert bbox_dict['x1'] == 10.0
        assert bbox_dict['y1'] == 20.0
        assert bbox_dict['x2'] == 110.0
        assert bbox_dict['y2'] == 120.0
        assert bbox_dict['confidence'] == 0.95
        assert bbox_dict['width'] == 100.0
        assert bbox_dict['height'] == 100.0
    
    def test_repr(self, sample_bbox):
        """Test string representation."""
        repr_str = repr(sample_bbox)
        
        assert "BoundingBox" in repr_str
        assert "10.0" in repr_str
        assert "0.950" in repr_str
    
    def test_with_landmarks(self):
        """Test bounding box with landmarks."""
        landmarks = np.array([[30, 40], [70, 40], [50, 60], [35, 85], [65, 85]])
        bbox = BoundingBox(10, 20, 110, 120, 0.95, landmarks=landmarks)
        
        assert bbox.landmarks is not None
        assert bbox.landmarks.shape == (5, 2)


class TestFaceDetectorInit:
    """Test FaceDetector initialization."""
    
    def test_init_default_params(self):
        """Test initialization with default parameters."""
        try:
            detector = FaceDetector()
            assert detector.min_confidence == 0.9
            assert detector.min_face_size == 20
            assert detector.keep_all is True
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        try:
            detector = FaceDetector(
                device='cpu',
                min_confidence=0.85,
                min_face_size=30,
                keep_all=False
            )
            
            assert detector.device == 'cpu'
            assert detector.min_confidence == 0.85
            assert detector.min_face_size == 30
            assert detector.keep_all is False
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_device_fallback_to_cpu(self):
        """Test that device falls back to CPU if CUDA unavailable."""
        try:
            detector = FaceDetector(device='cuda')
            
            # Device should be CPU if CUDA not available
            if not torch.cuda.is_available():
                assert detector.device == 'cpu'
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestFaceDetection:
    """Test face detection functionality."""
    
    def test_detect_faces_returns_list(self, sample_image):
        """Test that detect_faces returns a list."""
        try:
            detector = FaceDetector(device='cpu')
            bboxes = detector.detect_faces(sample_image)
            
            assert isinstance(bboxes, list)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_detect_faces_with_numpy_array(self):
        """Test detection with numpy array input."""
        try:
            detector = FaceDetector(device='cpu')
            img_array = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
            
            bboxes = detector.detect_faces(img_array)
            
            assert isinstance(bboxes, list)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_detect_faces_confidence_threshold(self, sample_image):
        """Test that detections respect confidence threshold."""
        try:
            detector = FaceDetector(device='cpu', min_confidence=0.95)
            bboxes = detector.detect_faces(sample_image)
            
            # All detections should have confidence >= threshold
            for bbox in bboxes:
                assert bbox.confidence >= 0.95
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestFaceCropping:
    """Test face cropping functionality."""
    
    def test_crop_face_returns_image(self, sample_image, sample_bbox):
        """Test that crop_face returns a PIL Image."""
        try:
            detector = FaceDetector(device='cpu')
            cropped = detector.crop_face(sample_image, sample_bbox)
            
            assert isinstance(cropped, Image.Image)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_crop_face_with_margin(self, sample_image, sample_bbox):
        """Test cropping with margin."""
        try:
            detector = FaceDetector(device='cpu')
            cropped = detector.crop_face(sample_image, sample_bbox, margin=0.1)
            
            assert isinstance(cropped, Image.Image)
            # Size should be larger than bbox due to margin
            assert cropped.width >= sample_bbox.width
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_crop_face_with_target_size(self, sample_image, sample_bbox):
        """Test cropping with target size."""
        try:
            detector = FaceDetector(device='cpu')
            target_size = (112, 112)
            cropped = detector.crop_face(
                sample_image, 
                sample_bbox, 
                target_size=target_size
            )
            
            assert cropped.size == target_size
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_crop_face_with_numpy_input(self, sample_bbox):
        """Test cropping with numpy array input."""
        try:
            detector = FaceDetector(device='cpu')
            img_array = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
            
            cropped = detector.crop_face(img_array, sample_bbox)
            
            assert isinstance(cropped, Image.Image)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestFacePreprocessing:
    """Test face preprocessing functionality."""
    
    def test_preprocess_face_returns_array_or_none(self, sample_image):
        """Test that preprocess_face returns array or None."""
        try:
            detector = FaceDetector(device='cpu')
            result = detector.preprocess_face(sample_image)
            
            # Should be None (no face in random image) or numpy array
            assert result is None or isinstance(result, np.ndarray)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_preprocess_face_target_size(self, sample_image):
        """Test preprocessing with target size."""
        try:
            detector = FaceDetector(device='cpu')
            target_size = (224, 224)
            result = detector.preprocess_face(sample_image, target_size=target_size)
            
            if result is not None:
                assert result.shape == (224, 224, 3)
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_preprocess_face_normalization(self, sample_image):
        """Test preprocessing with normalization."""
        try:
            detector = FaceDetector(device='cpu')
            result = detector.preprocess_face(sample_image, normalize=True)
            
            if result is not None:
                # Values should be in [0, 1] when normalized
                assert result.min() >= 0.0
                assert result.max() <= 1.0
        except ImportError:
            pytest.skip("facenet-pytorch not installed")
    
    def test_preprocess_face_no_normalization(self, sample_image):
        """Test preprocessing without normalization."""
        try:
            detector = FaceDetector(device='cpu')
            result = detector.preprocess_face(sample_image, normalize=False)
            
            if result is not None:
                # Values should be in [0, 255] when not normalized
                assert result.dtype == np.uint8
                assert result.max() <= 255
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestDetectorRepr:
    """Test detector string representation."""
    
    def test_repr(self):
        """Test __repr__ method."""
        try:
            detector = FaceDetector(device='cpu', min_confidence=0.85)
            repr_str = repr(detector)
            
            assert "FaceDetector" in repr_str
            assert "cpu" in repr_str
            assert "0.85" in repr_str
        except ImportError:
            pytest.skip("facenet-pytorch not installed")


class TestImportError:
    """Test behavior when facenet-pytorch is not installed."""
    
    def test_import_error_message(self, monkeypatch):
        """Test that helpful error message is shown if library missing."""
        # Mock the import to fail
        def mock_import(name, *args, **kwargs):
            if 'facenet_pytorch' in name:
                raise ImportError("No module named 'facenet_pytorch'")
            return __builtins__.__import__(name, *args, **kwargs)
        
        monkeypatch.setattr('builtins.__import__', mock_import)
        
        with pytest.raises(ImportError, match="facenet-pytorch is required"):
            FaceDetector()._init_detector()


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
