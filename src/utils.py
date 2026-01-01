"""Utility functions for face recognition system"""

import os
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Dictionary containing configuration
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured logger
    """
    log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO'))
    log_file = log_config.get('log_file', 'face_recognition.log')
    console = log_config.get('console', True)
    
    # Create logger
    logger = logging.getLogger('face_recognition')
    logger.setLevel(log_level)
    
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(log_level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    # Console handler
    if console:
        ch = logging.StreamHandler()
        ch.setLevel(log_level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    
    return logger


def ensure_dir(directory: str) -> None:
    """
    Create directory if it doesn't exist.
    
    Args:
        directory: Directory path to create
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def get_image_paths(directory: str, extensions: List[str] = None) -> List[str]:
    """
    Get all image file paths from a directory.
    
    Args:
        directory: Directory to search
        extensions: List of file extensions to include
        
    Returns:
        List of image file paths
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    image_paths = []
    files = os.listdir(directory)
    for root, _, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                image_paths.append(os.path.join(root, file))
    
    return image_paths


def load_image(image_path: str) -> np.ndarray:
    """
    Load image from file.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Image as numpy array (RGB)
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def save_image(image: np.ndarray, save_path: str) -> None:
    """
    Save image to file.
    
    Args:
        image: Image as numpy array (RGB)
        save_path: Path to save image
    """
    ensure_dir(os.path.dirname(save_path))
    # Convert RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, image_bgr)


def crop_face(image: np.ndarray, bbox: List[float], padding: float = 0.2) -> np.ndarray:
    """
    Crop face from image with padding.
    
    Args:
        image: Original image
        bbox: Bounding box [x1, y1, x2, y2]
        padding: Padding ratio around face
        
    Returns:
        Cropped face image
    """
    x1, y1, x2, y2 = bbox
    h, w = image.shape[:2]
    
    # Calculate padding
    face_w = x2 - x1
    face_h = y2 - y1
    pad_w = int(face_w * padding)
    pad_h = int(face_h * padding)
    
    # Apply padding with bounds checking
    x1 = max(0, int(x1 - pad_w))
    y1 = max(0, int(y1 - pad_h))
    x2 = min(w, int(x2 + pad_w))
    y2 = min(h, int(y2 + pad_h))
    
    # Crop face
    face = image[y1:y2, x1:x2]
    return face


def visualize_detections(image: np.ndarray, bboxes: List[List[float]], 
                        save_path: str = None) -> None:
    """
    Visualize face detections on image.
    
    Args:
        image: Original image
        bboxes: List of bounding boxes
        save_path: Optional path to save visualization
    """
    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                            fill=False, color='red', linewidth=2)
        plt.gca().add_patch(rect)
    
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    else:
        plt.show()
    
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], 
                         save_path: str = None) -> None:
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        labels: Class labels
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha='right')
    plt.yticks(tick_marks, labels)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    else:
        plt.show()
    
    plt.close()


def get_dataset_statistics(clustered_dir: str) -> Dict[str, Any]:
    """
    Get statistics about the clustered dataset.
    
    Args:
        clustered_dir: Directory containing clustered faces
        
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        'total_identities': 0,
        'total_images': 0,
        'images_per_identity': {},
        'min_images': float('inf'),
        'max_images': 0,
        'avg_images': 0
    }
    
    if not os.path.exists(clustered_dir):
        return stats
    
    identities = [d for d in os.listdir(clustered_dir) 
                 if os.path.isdir(os.path.join(clustered_dir, d))]
    
    stats['total_identities'] = len(identities)
    
    for identity in identities:
        identity_dir = os.path.join(clustered_dir, identity)
        images = get_image_paths(identity_dir)
        num_images = len(images)
        
        stats['images_per_identity'][identity] = num_images
        stats['total_images'] += num_images
        stats['min_images'] = min(stats['min_images'], num_images)
        stats['max_images'] = max(stats['max_images'], num_images)
    
    if stats['total_identities'] > 0:
        stats['avg_images'] = stats['total_images'] / stats['total_identities']
    
    return stats


def print_dataset_statistics(stats: Dict[str, Any]) -> None:
    """
    Print dataset statistics in a formatted way.
    
    Args:
        stats: Statistics dictionary from get_dataset_statistics
    """
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    print(f"Total Identities: {stats['total_identities']}")
    print(f"Total Images: {stats['total_images']}")
    print(f"Min Images per Identity: {stats['min_images']}")
    print(f"Max Images per Identity: {stats['max_images']}")
    print(f"Avg Images per Identity: {stats['avg_images']:.2f}")
    print("="*50 + "\n")
