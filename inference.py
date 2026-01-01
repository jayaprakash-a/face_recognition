"""Inference script for face recognition with MLflow tracking"""

import os
import argparse
import json
import logging
from typing import Dict, Any
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
import torch.nn as nn
import mlflow
import mlflow.pytorch

from src.utils import load_config, setup_logging


class FaceRecognitionInference:
    """Face recognition inference with MLflow tracking"""
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        """
        Initialize inference engine.
        
        Args:
            config: Configuration dictionary
            logger: Logger instance
        """
        self.config = config
        self.logger = logger
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Using device: {self.device}")
        
        # Image transformations
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Load model and label mapping
        self.model = None
        self.label_to_name = None
        self.load_model_and_labels()
    
    def load_model_and_labels(self):
        """Load trained model and label mapping"""
        models_dir = self.config['paths']['models']
        model_path = os.path.join(models_dir, "best_model.pth")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # Load label mapping
        label_map_path = os.path.join(models_dir, "label_mapping.json")
        with open(label_map_path, 'r') as f:
            self.label_to_name = json.load(f)
            self.label_to_name = {int(k): v for k, v in self.label_to_name.items()}
        
        num_classes = len(self.label_to_name)
        
        # Initialize model
        self.model = InceptionResnetV1(pretrained='vggface2', classify=False)
        self.model.logits = nn.Linear(512, num_classes)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.logger.info(f"Model loaded with {num_classes} classes")
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """
        Predict identity for a face image.
        
        Args:
            image_path: Path to face image
            
        Returns:
            Dictionary with prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            embeddings = self.model(image_tensor)
            outputs = self.model.logits(embeddings)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = probs.max(1)
        
        predicted_label = predicted.item()
        confidence_score = confidence.item()
        
        # Get minimum confidence threshold
        min_confidence = self.config['detection'].get('min_recognition_confidence', 0.70)
        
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
            predicted_identity = 'Unknown'
            predicted_label = -1
        else:
            predicted_identity = self.label_to_name[predicted_label]
        
        result = {
            'predicted_identity': predicted_identity,
            'confidence': confidence_score,
            'predicted_label': predicted_label,
            'top3_predictions': top3_predictions,
            'image_path': image_path
        }
        
        return result


def run_inference(config_path: str = "config/config.yaml", 
                 image_path: str = None,
                 log_to_mlflow: bool = True) -> Dict[str, Any]:
    """
    Run inference on a single image with optional MLflow tracking.
    
    Args:
        config_path: Path to configuration file
        image_path: Path to face image
        log_to_mlflow: Whether to log predictions to MLflow
        
    Returns:
        Prediction results
    """
    # Load configuration
    config = load_config(config_path)
    logger = setup_logging(config)
    
    logger.info("="*50)
    logger.info("STARTING FACE RECOGNITION INFERENCE")
    logger.info("="*50)
    
    if image_path is None:
        logger.error("No image path provided!")
        return None
    
    if not os.path.exists(image_path):
        logger.error(f"Image not found: {image_path}")
        return None
    
    # Initialize inference engine
    inference = FaceRecognitionInference(config, logger)
    
    # Predict
    result = inference.predict(image_path)
    
    # Log results
    logger.info(f"Image: {result['image_path']}")
    logger.info(f"Predicted Identity: {result['predicted_identity']}")
    logger.info(f"Confidence: {result['confidence']:.4f}")
    logger.info("Top 3 Predictions:")
    for i, pred in enumerate(result['top3_predictions'], 1):
        logger.info(f"  {i}. {pred['identity']}: {pred['confidence']:.4f}")
    
    # Log to MLflow if enabled
    if log_to_mlflow:
        mlflow_config = config.get('mlflow', {})
        tracking_uri = mlflow_config.get('tracking_uri', 'mlruns')
        experiment_name = mlflow_config.get('experiment_name', 'face_recognition')
        
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name="inference"):
            mlflow.log_param('image_path', image_path)
            mlflow.log_param('predicted_identity', result['predicted_identity'])
            mlflow.log_metric('confidence', result['confidence'])
            
            # Log top-3 predictions
            for i, pred in enumerate(result['top3_predictions'], 1):
                mlflow.log_param(f'top{i}_identity', pred['identity'])
                mlflow.log_metric(f'top{i}_confidence', pred['confidence'])
            
            logger.info(f"Logged to MLflow: {mlflow.get_tracking_uri()}")
    
    logger.info("="*50)
    
    return result


def main():
    """Main entry point for inference CLI"""
    parser = argparse.ArgumentParser(
        description="Face Recognition Inference - Predict identity from face image"
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to face image for inference'
    )
    
    parser.add_argument(
        '--no-mlflow',
        action='store_true',
        help='Disable MLflow logging'
    )
    
    args = parser.parse_args()
    
    result = run_inference(
        config_path=args.config,
        image_path=args.image,
        log_to_mlflow=not args.no_mlflow
    )
    
    if result:
        print(f"\n✅ Prediction: {result['predicted_identity']} (confidence: {result['confidence']:.2%})")


if __name__ == "__main__":
    main()
