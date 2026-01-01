"""Face detection module using MTCNN"""

import os
import logging
from typing import List, Tuple, Dict, Any
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from facenet_pytorch import MTCNN

from .utils import (
    load_config, get_image_paths, load_image, 
    save_image, crop_face, ensure_dir
)


def non_max_suppression(boxes: List[np.ndarray], probs: List[float], 
                       iou_threshold: float = 0.5) -> Tuple[List[np.ndarray], List[float]]:
    """
    Apply Non-Maximum Suppression to remove overlapping bounding boxes.
    
    Args:
        boxes: List of bounding boxes [x1, y1, x2, y2]
        probs: List of confidence scores
        iou_threshold: IoU threshold for considering boxes as overlapping
        
    Returns:
        Tuple of (filtered boxes, filtered probabilities)
    """
    if len(boxes) == 0:
        return [], []
    
    # Convert to numpy arrays
    boxes_array = np.array(boxes)
    probs_array = np.array(probs)
    
    # Get coordinates
    x1 = boxes_array[:, 0]
    y1 = boxes_array[:, 1]
    x2 = boxes_array[:, 2]
    y2 = boxes_array[:, 3]
    
    # Compute area of each box
    areas = (x2 - x1) * (y2 - y1)
    
    # Sort by confidence score (descending)
    order = probs_array.argsort()[::-1]
    
    keep = []
    while len(order) > 0:
        # Pick the box with highest confidence
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        # Compute IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        # Compute intersection area
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        intersection = w * h
        
        # Compute IoU
        iou = intersection / (areas[i] + areas[order[1:]] - intersection)
        
        # Keep boxes with IoU less than threshold
        indices = np.where(iou <= iou_threshold)[0]
        order = order[indices + 1]
    
    # Return filtered boxes and probabilities
    filtered_boxes = [boxes[i] for i in keep]
    filtered_probs = [probs[i] for i in keep]
    
    return filtered_boxes, filtered_probs


class FaceDetector:
    """Face detector using MTCNN model"""
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        """
        Initialize face detector.
        
        Args:
            config: Configuration dictionary
            logger: Logger instance
        """
        self.config = config
        self.logger = logger
        self.detection_config = config['detection']
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Using device: {self.device}")
        
        # Initialize MTCNN
        self.detector = MTCNN(
            image_size=self.detection_config['image_size'],
            margin=0,
            min_face_size=self.detection_config['min_face_size'],
            thresholds=[0.6, 0.7, self.detection_config['confidence_threshold']],
            device=self.device,
            keep_all=True
        )
        
        self.logger.info("MTCNN detector initialized")
    
    def detect_faces(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[float]]:
        """
        Detect faces in an image with NMS to prevent duplicates.
        
        Args:
            image: Input image (RGB)
            
        Returns:
            Tuple of (bounding boxes, confidence scores)
        """
        # Convert to PIL Image
        pil_image = Image.fromarray(image)
        
        # Detect faces
        boxes, probs = self.detector.detect(pil_image)
        
        if boxes is None:
            return [], []
        
        # Filter by confidence threshold
        threshold = self.detection_config['confidence_threshold']
        valid_indices = [i for i, prob in enumerate(probs) if prob >= threshold]
        
        boxes = [boxes[i] for i in valid_indices]
        probs = [probs[i] for i in valid_indices]
        
        # Apply Non-Maximum Suppression to remove overlapping boxes
        iou_threshold = self.detection_config.get('nms_iou_threshold', 0.5)
        boxes, probs = non_max_suppression(boxes, probs, iou_threshold)
        
        return boxes, probs
    
    def process_image(self, image_path: str, output_dir: str) -> int:
        """
        Process a single image and save detected faces.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save face crops
            
        Returns:
            Number of faces detected
        """
        try:
            # Load image
            image = load_image(image_path)
            
            # Detect faces
            boxes, probs = self.detect_faces(image)
            
            if len(boxes) == 0:
                return 0
            
            # Save each detected face
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            
            for i, (box, prob) in enumerate(zip(boxes, probs)):
                # Crop face with padding
                face = crop_face(image, box, self.detection_config['padding'])
                
                # Generate output filename
                output_filename = f"{image_name}_face_{i}_conf_{prob:.2f}.jpg"
                output_path = os.path.join(output_dir, output_filename)
                
                # Save face crop
                save_image(face, output_path)
            
            return len(boxes)
            
        except Exception as e:
            self.logger.error(f"Error processing {image_path}: {str(e)}")
            return 0
    
    def process_directory(self, input_dir: str, output_dir: str) -> Dict[str, int]:
        """
        Process all images in a directory.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save face crops
            
        Returns:
            Dictionary with processing statistics
        """
        self.logger.info(f"Processing images from: {input_dir}")
        
        # Ensure output directory exists
        ensure_dir(output_dir)
        
        # Get all image paths
        image_paths = get_image_paths(input_dir)
        total_images = len(image_paths)
        
        if total_images == 0:
            self.logger.warning(f"No images found in {input_dir}")
            return {'total_images': 0, 'total_faces': 0, 'images_with_faces': 0}
        
        self.logger.info(f"Found {total_images} images")
        
        # Process images
        total_faces = 0
        images_with_faces = 0
        
        for image_path in tqdm(image_paths, desc="Detecting faces"):
            num_faces = self.process_image(image_path, output_dir)
            total_faces += num_faces
            if num_faces > 0:
                images_with_faces += 1
        
        stats = {
            'total_images': total_images,
            'total_faces': total_faces,
            'images_with_faces': images_with_faces,
            'avg_faces_per_image': total_faces / total_images if total_images > 0 else 0
        }
        
        self.logger.info(f"Detection complete: {total_faces} faces from {images_with_faces}/{total_images} images")
        
        return stats


def run_face_detection(config_path: str = "config/config.yaml") -> None:
    """
    Run face detection pipeline.
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    from .utils import setup_logging
    logger = setup_logging(config)
    
    logger.info("="*50)
    logger.info("STARTING FACE DETECTION")
    logger.info("="*50)
    
    # Initialize detector
    detector = FaceDetector(config, logger)
    
    # Get paths from config
    input_dir = config['paths']['raw_photos']
    output_dir = config['paths']['detected_faces']
    
    # Process images
    stats = detector.process_directory(input_dir, output_dir)
    
    # Print statistics
    logger.info("="*50)
    logger.info("DETECTION STATISTICS")
    logger.info("="*50)
    logger.info(f"Total images processed: {stats['total_images']}")
    logger.info(f"Images with faces: {stats['images_with_faces']}")
    logger.info(f"Total faces detected: {stats['total_faces']}")
    logger.info(f"Average faces per image: {stats['avg_faces_per_image']:.2f}")
    logger.info("="*50)


if __name__ == "__main__":
    run_face_detection()
