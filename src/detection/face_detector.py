"""
Face detection wrapper module.

This module provides a unified interface for face detection using MTCNN.
"""

from typing import List, Tuple, Optional, Union
import numpy as np
from PIL import Image
import torch


class BoundingBox:
    """
    Represents a bounding box for a detected face.
    """
    
    def __init__(self, 
                 x1: float, 
                 y1: float, 
                 x2: float, 
                 y2: float, 
                 confidence: float = 1.0,
                 landmarks: Optional[np.ndarray] = None):
        """
        Initialize bounding box.
        
        Args:
            x1: Left x coordinate.
            y1: Top y coordinate.
            x2: Right x coordinate.
            y2: Bottom y coordinate.
            confidence: Detection confidence score.
            landmarks: Optional facial landmarks (5 points: left eye, right eye, nose, left mouth, right mouth).
        """
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.confidence = float(confidence)
        self.landmarks = landmarks
    
    @property
    def width(self) -> float:
        """Get bounding box width."""
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        """Get bounding box height."""
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        """Get bounding box area."""
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[float, float]:
        """Get center coordinates (x, y)."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def to_list(self) -> List[float]:
        """Convert to list [x1, y1, x2, y2]."""
        return [self.x1, self.y1, self.x2, self.y2]
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'x1': self.x1,
            'y1': self.y1,
            'x2': self.x2,
            'y2': self.y2,
            'confidence': self.confidence,
            'width': self.width,
            'height': self.height
        }
    
    def __repr__(self) -> str:
        return f"BoundingBox(x1={self.x1:.1f}, y1={self.y1:.1f}, x2={self.x2:.1f}, y2={self.y2:.1f}, conf={self.confidence:.3f})"


class FaceDetector:
    """
    Face detector using MTCNN.
    
    This class provides a unified interface for detecting faces in images
    using the MTCNN (Multi-task Cascaded Convolutional Networks) model.
    """
    
    def __init__(self,
                 device: str = 'cuda',
                 min_confidence: float = 0.9,
                 min_face_size: int = 20,
                 keep_all: bool = True):
        """
        Initialize face detector.
        
        Args:
            device: Device to run on ('cuda' or 'cpu').
            min_confidence: Minimum confidence threshold for detections.
            min_face_size: Minimum face size in pixels.
            keep_all: Whether to keep all detections or only the best one.
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.min_confidence = min_confidence
        self.min_face_size = min_face_size
        self.keep_all = keep_all
        
        # Initialize MTCNN
        self._init_detector()
    
    def _init_detector(self) -> None:
        """Initialize the MTCNN detector."""
        try:
            from facenet_pytorch import MTCNN
            
            self.detector = MTCNN(
                keep_all=self.keep_all,
                device=self.device,
                min_face_size=self.min_face_size,
                thresholds=[0.6, 0.7, self.min_confidence]  # P-Net, R-Net, O-Net thresholds
            )
            
        except ImportError:
            raise ImportError(
                "facenet-pytorch is required for face detection. "
                "Install it with: pip install facenet-pytorch"
            )
    
    def detect_faces(self, 
                    image: Union[Image.Image, np.ndarray]) -> List[BoundingBox]:
        """
        Detect faces in an image.
        
        Args:
            image: PIL Image or numpy array (RGB).
            
        Returns:
            List of BoundingBox objects for detected faces.
        """
        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Detect faces
        boxes, probs, landmarks = self.detector.detect(image, landmarks=True)
        
        # Convert to BoundingBox objects
        bboxes = []
        
        if boxes is not None:
            for i, (box, prob) in enumerate(zip(boxes, probs)):
                if prob >= self.min_confidence:
                    landmarks_i = landmarks[i] if landmarks is not None else None
                    
                    bbox = BoundingBox(
                        x1=box[0],
                        y1=box[1],
                        x2=box[2],
                        y2=box[3],
                        confidence=prob,
                        landmarks=landmarks_i
                    )
                    bboxes.append(bbox)
        
        return bboxes
    
    def crop_face(self, 
                 image: Union[Image.Image, np.ndarray],
                 bbox: BoundingBox,
                 margin: float = 0.0,
                 target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
        """
        Crop face region from image.
        
        Args:
            image: Input image.
            bbox: Bounding box of face.
            margin: Margin to add around face (fraction of face size).
            target_size: Optional (width, height) to resize to.
            
        Returns:
            Cropped face image.
        """
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Add margin
        width, height = image.size
        
        x1 = max(0, int(bbox.x1 - margin * bbox.width))
        y1 = max(0, int(bbox.y1 - margin * bbox.height))
        x2 = min(width, int(bbox.x2 + margin * bbox.width))
        y2 = min(height, int(bbox.y2 + margin * bbox.height))
        
        # Crop
        cropped = image.crop((x1, y1, x2, y2))
        
        # Resize if needed
        if target_size is not None:
            cropped = cropped.resize(target_size, Image.LANCZOS)
        
        return cropped
    
    def preprocess_face(self,
                       image: Union[Image.Image, np.ndarray],
                       target_size: Tuple[int, int] = (112, 112),
                       normalize: bool = True) -> Optional[np.ndarray]:
        """
        Detect and preprocess a single face from an image.
        
        Args:
            image: Input image.
            target_size: Target size for output.
            normalize: Whether to normalize to [0, 1].
            
        Returns:
            Preprocessed face array or None if no face detected.
        """
        # Detect faces
        bboxes = self.detect_faces(image)
        
        if len(bboxes) == 0:
            return None
        
        # Use the most confident detection
        bbox = max(bboxes, key=lambda b: b.confidence)
        
        # Crop face
        face = self.crop_face(image, bbox, margin=0.1, target_size=target_size)
        
        # Convert to array
        face_array = np.array(face)
        
        # Normalize if requested
        if normalize:
            face_array = face_array.astype(np.float32) / 255.0
        
        return face_array
    
    def __repr__(self) -> str:
        return (f"FaceDetector(device={self.device}, "
                f"min_confidence={self.min_confidence}, "
                f"min_face_size={self.min_face_size})")


def create_face_detector(config_path: str = "configs/config.yaml") -> FaceDetector:
    """
    Create face detector from configuration.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configured FaceDetector instance.
    """
    from src.utils.config_loader import Config
    
    config = Config(config_path)
    
    return FaceDetector(
        device=config.get("face_detection.device"),
        min_confidence=config.get("face_detection.min_confidence"),
        min_face_size=config.get("face_detection.min_face_size"),
        keep_all=True
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Test face detection")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--output", type=str, help="Output path for visualization")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Create detector
    detector = FaceDetector(device=args.device)
    
    # Load image
    image = Image.open(args.image).convert('RGB')
    
    # Detect faces
    print(f"Detecting faces in {args.image}...")
    bboxes = detector.detect_faces(image)
    
    print(f"\nFound {len(bboxes)} face(s):")
    for i, bbox in enumerate(bboxes):
        print(f"  {i+1}. {bbox}")
    
    # Visualize if output path provided
    if args.output and len(bboxes) > 0:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        fig, ax = plt.subplots(1, figsize=(10, 10))
        ax.imshow(image)
        
        for bbox in bboxes:
            rect = patches.Rectangle(
                (bbox.x1, bbox.y1),
                bbox.width,
                bbox.height,
                linewidth=2,
                edgecolor='r',
                facecolor='none'
            )
            ax.add_patch(rect)
            
            ax.text(
                bbox.x1,
                bbox.y1 - 10,
                f'{bbox.confidence:.2f}',
                color='red',
                fontsize=12,
                bbox=dict(facecolor='white', alpha=0.7)
            )
        
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(args.output, dpi=150, bbox_inches='tight')
        print(f"\n✅ Visualization saved to {args.output}")
