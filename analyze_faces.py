"""
Standalone Face Analysis Script
Detect and recognize all faces in an image

Requirements:
- torch
- torchvision
- facenet-pytorch
- numpy
- Pillow
- matplotlib
- opencv-python

Usage:
    python analyze_faces.py --image photo.jpg --model-dir path/to/models
"""

import os
import argparse
import json
import logging
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from PIL import Image
import cv2
import torch
from torchvision import transforms
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ============================================================================
# CONFIGURATION (Embedded - no external config file needed)
# ============================================================================

DEFAULT_CONFIG = {
    'detection': {
        'confidence_threshold': 0.95,
        'min_face_size': 40,
        'image_size': 160,
        'nms_iou_threshold': 0.4,
        'min_recognition_confidence': 0.70,
        'padding': 0.2
    }
}


# ============================================================================
# UTILITY FUNCTIONS (Embedded - no external utils module needed)
# ============================================================================

def setup_logger(verbose: bool = False) -> logging.Logger:
    """Setup logging"""
    logger = logging.getLogger('FaceAnalysis')
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def load_image(image_path: str) -> np.ndarray:
    """Load image from file"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def non_max_suppression(boxes: List[np.ndarray], probs: List[float], 
                        iou_threshold: float = 0.5) -> Tuple[List[np.ndarray], List[float]]:
    """Apply Non-Maximum Suppression to remove overlapping boxes"""
    if len(boxes) == 0:
        return [], []
    
    boxes_array = np.array([box for box in boxes])
    probs_array = np.array(probs)
    
    # Sort by confidence
    indices = np.argsort(probs_array)[::-1]
    
    keep = []
    while len(indices) > 0:
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
        
        # Calculate IoU with remaining boxes
        current_box = boxes_array[current]
        remaining_boxes = boxes_array[indices[1:]]
        
        # Calculate intersection
        x1 = np.maximum(current_box[0], remaining_boxes[:, 0])
        y1 = np.maximum(current_box[1], remaining_boxes[:, 1])
        x2 = np.minimum(current_box[2], remaining_boxes[:, 2])
        y2 = np.minimum(current_box[3], remaining_boxes[:, 3])
        
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        
        # Calculate union
        current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        remaining_areas = (remaining_boxes[:, 2] - remaining_boxes[:, 0]) * \
                         (remaining_boxes[:, 3] - remaining_boxes[:, 1])
        union = current_area + remaining_areas - intersection
        
        # Calculate IoU
        iou = intersection / union
        
        # Keep boxes with IoU below threshold
        indices = indices[1:][iou < iou_threshold]
    
    filtered_boxes = [boxes[i] for i in keep]
    filtered_probs = [probs[i] for i in keep]
    
    return filtered_boxes, filtered_probs


# ============================================================================
# FACE ANALYZER CLASS
# ============================================================================

class FaceAnalyzer:
    """Standalone face analyzer - detect and recognize faces"""
    
    def __init__(self, model_dir: str, config: Optional[Dict[str, Any]] = None, 
                 logger: Optional[logging.Logger] = None):
        """
        Initialize face analyzer.
        
        Args:
            model_dir: Directory containing model files (best_model.pth, label_mapping.json)
            config: Optional configuration dictionary (uses defaults if not provided)
            logger: Optional logger instance
        """
        self.model_dir = model_dir
        self.config = config or DEFAULT_CONFIG
        self.logger = logger or setup_logger()
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Using device: {self.device}")
        
        # Initialize face detector (MTCNN)
        detection_config = self.config['detection']
        self.detector = MTCNN(
            image_size=detection_config['image_size'],
            margin=0,
            min_face_size=detection_config['min_face_size'],
            thresholds=[0.6, 0.7, detection_config['confidence_threshold']],
            device=self.device,
            keep_all=True
        )
        
        # Image transformations for recognition
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load recognition model and labels
        self.recognition_model = None
        self.label_to_name = None
        self.load_recognition_model()
    
    def load_recognition_model(self):
        """Load trained face recognition model"""
        model_path = os.path.join(self.model_dir, "best_model.pth")
        
        if not os.path.exists(model_path):
            self.logger.warning(f"Recognition model not found at {model_path}")
            self.logger.warning("Face detection will work, but recognition will be disabled")
            return
        
        # Load label mapping
        label_map_path = os.path.join(self.model_dir, "label_mapping.json")
        with open(label_map_path, 'r') as f:
            self.label_to_name = json.load(f)
            self.label_to_name = {int(k): v for k, v in self.label_to_name.items()}
        
        num_classes = len(self.label_to_name)
        
        # Initialize and load model
        self.recognition_model = InceptionResnetV1(pretrained='vggface2', classify=False)
        self.recognition_model.logits = nn.Linear(512, num_classes)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.recognition_model.load_state_dict(checkpoint['model_state_dict'])
        self.recognition_model.to(self.device)
        self.recognition_model.eval()
        
        self.logger.info(f"Recognition model loaded with {num_classes} identities")
    
    def detect_faces(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[float]]:
        """Detect all faces in image"""
        pil_image = Image.fromarray(image)
        boxes, probs = self.detector.detect(pil_image)
        
        if boxes is None:
            return [], []
        
        # Apply confidence threshold and NMS
        threshold = self.config['detection']['confidence_threshold']
        valid_indices = [i for i, prob in enumerate(probs) if prob >= threshold]
        
        boxes = [boxes[i] for i in valid_indices]
        probs = [probs[i] for i in valid_indices]
        
        iou_threshold = self.config['detection']['nms_iou_threshold']
        boxes, probs = non_max_suppression(boxes, probs, iou_threshold)
        
        return boxes, probs
    
    def recognize_face(self, face_image: np.ndarray) -> Dict[str, Any]:
        """Recognize identity of a face"""
        if self.recognition_model is None:
            return {
                'identity': 'Unknown',
                'confidence': 0.0,
                'label': -1,
                'top3': []
            }
        
        # Preprocess face
        face_pil = Image.fromarray(face_image)
        face_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            embeddings = self.recognition_model(face_tensor)
            outputs = self.recognition_model.logits(embeddings)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = probs.max(1)
        
        predicted_label = predicted.item()
        confidence_score = confidence.item()
        
        # Get minimum confidence threshold
        min_confidence = self.config['detection']['min_recognition_confidence']
        
        # Get top-3 predictions
        top3_probs, top3_indices = probs.topk(min(3, len(self.label_to_name)), dim=1)
        top3_predictions = []
        for prob, idx in zip(top3_probs[0], top3_indices[0]):
            top3_predictions.append({
                'identity': self.label_to_name[idx.item()],
                'confidence': prob.item()
            })
        
        # Check if confidence meets threshold
        if confidence_score < min_confidence:
            return {
                'identity': 'Unknown',
                'confidence': confidence_score,
                'label': -1,
                'top3': top3_predictions
            }
        
        return {
            'identity': self.label_to_name[predicted_label],
            'confidence': confidence_score,
            'label': predicted_label,
            'top3': top3_predictions
        }
    
    def crop_face(self, image: np.ndarray, bbox: List[float]) -> np.ndarray:
        """Crop face from image with padding"""
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        # Calculate padding
        padding = self.config['detection']['padding']
        face_w = x2 - x1
        face_h = y2 - y1
        pad_w = int(face_w * padding)
        pad_h = int(face_h * padding)
        
        # Apply padding with bounds checking
        x1 = max(0, int(x1 - pad_w))
        y1 = max(0, int(y1 - pad_h))
        x2 = min(w, int(x2 + pad_w))
        y2 = min(h, int(y2 + pad_h))
        
        return image[y1:y2, x1:x2]
    
    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """Analyze image for all faces and identify them"""
        self.logger.info(f"Analyzing image: {image_path}")
        
        # Load image
        image = load_image(image_path)
        
        # Detect faces
        boxes, detection_probs = self.detect_faces(image)
        
        self.logger.info(f"Detected {len(boxes)} faces")
        
        # Recognize each face
        faces = []
        for i, (bbox, det_prob) in enumerate(zip(boxes, detection_probs)):
            # Crop face
            face_crop = self.crop_face(image, bbox)
            
            # Recognize
            recognition_result = self.recognize_face(face_crop)
            
            # Store results
            faces.append({
                'face_id': i,
                'bbox': bbox.tolist() if isinstance(bbox, np.ndarray) else bbox,
                'detection_confidence': float(det_prob),
                'identity': recognition_result['identity'],
                'recognition_confidence': recognition_result['confidence'],
                'top3_predictions': recognition_result['top3']
            })
            
            self.logger.info(f"  Face {i}: {recognition_result['identity']} "
                           f"(confidence: {recognition_result['confidence']:.2%})")
        
        # Filter duplicate identities - keep only highest confidence for each identity
        identity_best_faces = {}
        for face in faces:
            identity = face['identity']
            confidence = face['recognition_confidence']
            
            # Skip "Unknown" from deduplication
            if identity == 'Unknown':
                continue
            
            # Keep the face with highest confidence for this identity
            if identity not in identity_best_faces or confidence > identity_best_faces[identity]['recognition_confidence']:
                identity_best_faces[identity] = face
        
        # Collect all Unknown faces and best faces for each identity
        filtered_faces = []
        for face in faces:
            if face['identity'] == 'Unknown':
                filtered_faces.append(face)
            elif face in identity_best_faces.values():
                filtered_faces.append(face)
        
        # Log filtering results
        if len(faces) != len(filtered_faces):
            removed_count = len(faces) - len(filtered_faces)
            self.logger.info(f"Filtered {removed_count} duplicate identity detections")
        
        # Re-assign face IDs after filtering
        for i, face in enumerate(filtered_faces):
            face['face_id'] = i
        
        # Filter out Unknown identities from final results
        final_faces = [f for f in filtered_faces if f['identity'] != 'Unknown']
        
        # Get unique identities (excluding Unknown)
        unique_identities = list(set([f['identity'] for f in final_faces]))
        
        # Log filtering results
        unknown_count = len(filtered_faces) - len(final_faces)
        if unknown_count > 0:
            self.logger.info(f"Filtered out {unknown_count} Unknown faces from final results")
        
        return {
            'image_path': image_path,
            'num_faces': len(final_faces),
            'faces': final_faces,
            'unique_identities': unique_identities,
            'image_shape': image.shape
        }
    
    def visualize_results(self, image_path: str, results: Dict[str, Any], 
                         output_path: Optional[str] = None) -> str:
        """Create visualization of face analysis results"""
        # Load image
        image = load_image(image_path)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        ax.imshow(image)
        
        # Color palette for different identities
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        identity_colors = {}
        
        # Draw bounding boxes and labels
        for face in results['faces']:
            bbox = face['bbox']
            identity = face['identity']
            confidence = face['recognition_confidence']
            face_id = face['face_id']
            
            # Assign color to identity
            if identity not in identity_colors:
                identity_colors[identity] = colors[len(identity_colors) % 10]
            
            color = identity_colors[identity]
            
            # Draw bounding box
            x1, y1, x2, y2 = bbox
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=3, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add label with background
            label = f"{identity}\n{confidence:.1%}"
            ax.text(
                x1, y1 - 10, label,
                fontsize=12, color='white', weight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.8)
            )
            
            # Add face ID
            ax.text(
                x2 - 20, y1 + 20, f"#{face_id}",
                fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle='circle,pad=0.3', facecolor=color, alpha=0.9)
            )
        
        # Add title
        title = f"Face Analysis: {results['num_faces']} faces detected\n"
        title += f"Identities: {', '.join(results['unique_identities'])}"
        ax.set_title(title, fontsize=16, weight='bold', pad=20)
        ax.axis('off')
        
        # Save or show
        if output_path is None:
            output_path = image_path.replace('.', '_analyzed.')
        
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        self.logger.info(f"Visualization saved to: {output_path}")
        
        return output_path


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point for face analysis CLI"""
    parser = argparse.ArgumentParser(
        description="Standalone Face Analysis - Detect and recognize all faces in an image"
    )
    
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to input image'
    )
    
    parser.add_argument(
        '--model-dir',
        type=str,
        default='data/models',
        help='Directory containing model files (default: data/models)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save annotated image (default: <input>_analyzed.<ext>)'
    )
    
    parser.add_argument(
        '--save-json',
        action='store_true',
        help='Save results as JSON file'
    )
    
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='Disable visualization output'
    )
    
    parser.add_argument(
        '--confidence-threshold',
        type=float,
        default=0.95,
        help='Detection confidence threshold (default: 0.95)'
    )
    
    parser.add_argument(
        '--min-recognition-confidence',
        type=float,
        default=0.70,
        help='Minimum recognition confidence (default: 0.70)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup logger
    logger = setup_logger(args.verbose)
    
    logger.info("="*60)
    logger.info("STANDALONE FACE ANALYSIS")
    logger.info("="*60)
    
    # Check if image exists
    if not os.path.exists(args.image):
        logger.error(f"Image not found: {args.image}")
        return
    
    # Check if model directory exists
    if not os.path.exists(args.model_dir):
        logger.error(f"Model directory not found: {args.model_dir}")
        return
    
    # Create config with command-line overrides
    config = DEFAULT_CONFIG.copy()
    config['detection']['confidence_threshold'] = args.confidence_threshold
    config['detection']['min_recognition_confidence'] = args.min_recognition_confidence
    
    # Initialize analyzer
    analyzer = FaceAnalyzer(args.model_dir, config, logger)
    
    # Analyze image
    results = analyzer.analyze_image(args.image)
    
    # Print summary
    logger.info("="*60)
    logger.info("ANALYSIS SUMMARY")
    logger.info("="*60)
    logger.info(f"Image: {results['image_path']}")
    logger.info(f"Faces detected: {results['num_faces']}")
    logger.info(f"Unique identities: {len(results['unique_identities'])}")
    logger.info(f"Identities found: {', '.join(results['unique_identities'])}")
    logger.info("")
    logger.info("Face Details:")
    for face in results['faces']:
        logger.info(f"  Face #{face['face_id']}: {face['identity']} "
                   f"(confidence: {face['recognition_confidence']:.2%})")
    logger.info("="*60)
    
    # Save JSON if requested
    if args.save_json:
        json_path = args.image.replace('.', '_results.').rsplit('.', 1)[0] + '.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {json_path}")
    
    # Create visualization if not disabled
    if not args.no_visualization:
        viz_path = analyzer.visualize_results(args.image, results, args.output)
        print(f"\n✅ Analysis complete! Visualization saved to: {viz_path}")
    else:
        print(f"\n✅ Analysis complete! Found {results['num_faces']} faces")
    
    # Print identities found
    if results['num_faces'] > 0:
        print(f"📋 Identities: {', '.join(results['unique_identities'])}")


if __name__ == "__main__":
    main()
