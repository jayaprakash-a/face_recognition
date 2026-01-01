"""Model evaluation module"""

import os
import logging
import json
from typing import Dict, Any, List
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
from tqdm import tqdm
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

from .utils import load_config, plot_confusion_matrix, ensure_dir
from .face_recognition import FaceDataset


class ModelEvaluator:
    """Evaluate trained face recognition model"""
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        """
        Initialize evaluator.
        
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
    
    def load_model(self, model_path: str, num_classes: int):
        """
        Load trained model.
        
        Args:
            model_path: Path to model checkpoint
            num_classes: Number of classes
            
        Returns:
            Loaded model
        """
        self.logger.info(f"Loading model from {model_path}")
        
        # Initialize model
        model = InceptionResnetV1(pretrained='vggface2', classify=False)
        model.logits = nn.Linear(512, num_classes)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        self.logger.info(f"Model loaded (val_acc: {checkpoint.get('val_acc', 'N/A')})")
        
        return model
    
    def evaluate(self, model, test_loader) -> Dict[str, Any]:
        """
        Evaluate model on test set.
        
        Args:
            model: Trained model
            test_loader: Test data loader
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.logger.info("Evaluating model...")
        
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="Evaluating"):
                images = images.to(self.device)
                
                # Get predictions
                embeddings = model(images)
                outputs = model.logits(embeddings)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(all_labels, all_predictions),
            'precision': precision_score(all_labels, all_predictions, average='weighted', zero_division=0),
            'recall': recall_score(all_labels, all_predictions, average='weighted', zero_division=0),
            'f1_score': f1_score(all_labels, all_predictions, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(all_labels, all_predictions).tolist(),
            'num_samples': len(all_labels)
        }
        
        return metrics, all_predictions, all_labels, all_probs
    
    def generate_report(self, metrics: Dict[str, Any], label_to_name: Dict[int, str],
                       all_predictions: np.ndarray, all_labels: np.ndarray,
                       save_dir: str) -> None:
        """
        Generate evaluation report.
        
        Args:
            metrics: Evaluation metrics
            label_to_name: Label to name mapping
            all_predictions: All predictions
            all_labels: All true labels
            save_dir: Directory to save report
        """
        self.logger.info("Generating evaluation report...")
        
        # Print metrics
        self.logger.info("="*50)
        self.logger.info("EVALUATION RESULTS")
        self.logger.info("="*50)
        self.logger.info(f"Accuracy: {metrics['accuracy']*100:.2f}%")
        self.logger.info(f"Precision: {metrics['precision']*100:.2f}%")
        self.logger.info(f"Recall: {metrics['recall']*100:.2f}%")
        self.logger.info(f"F1-Score: {metrics['f1_score']*100:.2f}%")
        self.logger.info(f"Test Samples: {metrics['num_samples']}")
        self.logger.info("="*50)
        
        # Save metrics to JSON
        metrics_path = os.path.join(save_dir, "evaluation_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        self.logger.info(f"Saved metrics to {metrics_path}")
        
        # Generate classification report
        label_names = [label_to_name[i] for i in sorted(label_to_name.keys())]
        report = classification_report(all_labels, all_predictions, 
                                      target_names=label_names, zero_division=0)
        
        report_path = os.path.join(save_dir, "classification_report.txt")
        with open(report_path, 'w') as f:
            f.write(report)
        self.logger.info(f"Saved classification report to {report_path}")
        
        # Plot confusion matrix
        if self.config['evaluation'].get('confusion_matrix', True):
            cm = np.array(metrics['confusion_matrix'])
            cm_path = os.path.join(save_dir, "confusion_matrix.png")
            plot_confusion_matrix(cm, label_names, cm_path)
            self.logger.info(f"Saved confusion matrix to {cm_path}")
    
    def find_misclassified(self, test_paths: List[str], all_predictions: np.ndarray,
                          all_labels: np.ndarray, save_dir: str) -> None:
        """
        Find and save misclassified examples.
        
        Args:
            test_paths: Test image paths
            all_predictions: Predicted labels
            all_labels: True labels
            save_dir: Directory to save results
        """
        misclassified_indices = np.where(all_predictions != all_labels)[0]
        
        if len(misclassified_indices) == 0:
            self.logger.info("No misclassified examples!")
            return
        
        self.logger.info(f"Found {len(misclassified_indices)} misclassified examples")
        
        misclassified_data = []
        for idx in misclassified_indices:
            misclassified_data.append({
                'image_path': test_paths[idx],
                'true_label': int(all_labels[idx]),
                'predicted_label': int(all_predictions[idx])
            })
        
        # Save misclassified examples
        errors_path = os.path.join(save_dir, "misclassified_examples.json")
        with open(errors_path, 'w') as f:
            json.dump(misclassified_data, f, indent=2)
        
        self.logger.info(f"Saved misclassified examples to {errors_path}")
    
    def log_sample_images_to_mlflow(self, test_paths: List[str], 
                                     all_predictions: np.ndarray,
                                     all_labels: np.ndarray, 
                                     all_probs: np.ndarray,
                                     label_to_name: Dict[int, str],
                                     save_dir: str,
                                     num_samples: int = 20) -> None:
        """
        Log randomly sampled test images with predictions to MLflow.
        
        Args:
            test_paths: Test image paths
            all_predictions: Predicted labels
            all_labels: True labels
            all_probs: Prediction probabilities
            label_to_name: Label to name mapping
            save_dir: Directory to save images
            num_samples: Number of samples to log
        """
        self.logger.info(f"Logging {num_samples} sample images to MLflow...")
        
        # Randomly sample indices
        num_samples = min(num_samples, len(test_paths))
        sample_indices = np.random.choice(len(test_paths), num_samples, replace=False)
        
        # Create directory for sample images
        samples_dir = os.path.join(save_dir, "sample_predictions")
        ensure_dir(samples_dir)
        
        for idx in sample_indices:
            image_path = test_paths[idx]
            true_label = all_labels[idx]
            pred_label = all_predictions[idx]
            confidence = all_probs[idx][pred_label]
            
            true_name = label_to_name[true_label]
            pred_name = label_to_name[int(pred_label)]
            
            # Load image
            try:
                img = Image.open(image_path).convert('RGB')
                
                # Create figure with image and labels
                fig, ax = plt.subplots(1, 1, figsize=(6, 6))
                ax.imshow(img)
                ax.axis('off')
                
                # Determine if prediction is correct
                is_correct = true_label == pred_label
                color = 'green' if is_correct else 'red'
                status = '✓' if is_correct else '✗'
                
                # Add text with prediction info
                title = f"{status} True: {true_name}\nPred: {pred_name} ({confidence:.2%})"
                ax.set_title(title, fontsize=12, color=color, weight='bold')
                
                # Add border
                rect = patches.Rectangle((0, 0), img.width-1, img.height-1,
                                        linewidth=3, edgecolor=color, facecolor='none')
                ax.add_patch(rect)
                
                # Save figure
                sample_filename = f"sample_{idx:03d}_{true_name}_pred_{pred_name}.png"
                sample_path = os.path.join(samples_dir, sample_filename)
                plt.savefig(sample_path, bbox_inches='tight', dpi=100)
                plt.close()
                
                # Log to MLflow
                mlflow.log_artifact(sample_path, artifact_path="sample_predictions")
                
            except Exception as e:
                self.logger.warning(f"Failed to log image {image_path}: {str(e)}")
        
        self.logger.info(f"Logged {num_samples} sample images to MLflow")


def run_evaluation(config_path: str = "config/config.yaml") -> None:
    """
    Run model evaluation pipeline with MLflow tracking.
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    from .utils import setup_logging
    logger = setup_logging(config)
    
    logger.info("="*50)
    logger.info("STARTING MODEL EVALUATION")
    logger.info("="*50)
    
    # Set MLflow tracking URI and experiment
    mlflow_config = config.get('mlflow', {})
    tracking_uri = mlflow_config.get('tracking_uri', 'mlruns')
    experiment_name = mlflow_config.get('experiment_name', 'face_recognition')
    
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    # Start MLflow run
    with mlflow.start_run(run_name=mlflow_config.get('eval_run_name', 'evaluation_run')):
        logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
        logger.info(f"MLflow experiment: {experiment_name}")
        logger.info(f"MLflow run ID: {mlflow.active_run().info.run_id}")
        
        # Initialize evaluator
        evaluator = ModelEvaluator(config, logger)
        
        # Get paths
        models_dir = config['paths']['models']
        model_path = os.path.join(models_dir, "best_model.pth")
        
        if not os.path.exists(model_path):
            logger.error(f"Model not found at {model_path}")
            logger.error("Please train the model first!")
            return
        
        # Load label mapping
        label_map_path = os.path.join(models_dir, "label_mapping.json")
        with open(label_map_path, 'r') as f:
            label_to_name = json.load(f)
            # Convert keys back to int
            label_to_name = {int(k): v for k, v in label_to_name.items()}
        
        # Load test data
        test_data_path = os.path.join(models_dir, "test_data.json")
        with open(test_data_path, 'r') as f:
            test_data = json.load(f)
        
        test_paths = test_data['image_paths']
        test_labels = test_data['labels']
        
        logger.info(f"Loaded {len(test_paths)} test samples")
        
        # Log test set info
        mlflow.log_param('test_size', len(test_paths))
        mlflow.log_param('num_classes', len(label_to_name))
        
        # Create test dataset and loader
        test_dataset = FaceDataset(test_paths, test_labels, evaluator.transform, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
        
        # Load model
        num_classes = len(label_to_name)
        model = evaluator.load_model(model_path, num_classes)
        
        # Evaluate
        metrics, all_predictions, all_labels, all_probs = evaluator.evaluate(model, test_loader)
        
        # Log evaluation metrics to MLflow
        mlflow.log_metrics({
            'test_accuracy': metrics['accuracy'] * 100,
            'test_precision': metrics['precision'] * 100,
            'test_recall': metrics['recall'] * 100,
            'test_f1_score': metrics['f1_score'] * 100,
            'num_test_samples': metrics['num_samples']
        })
        
        # Generate report
        evaluator.generate_report(metrics, label_to_name, all_predictions, all_labels, models_dir)
        
        # Log artifacts to MLflow
        mlflow.log_artifact(os.path.join(models_dir, "evaluation_metrics.json"))
        mlflow.log_artifact(os.path.join(models_dir, "classification_report.txt"))
        
        if config['evaluation'].get('confusion_matrix', True):
            mlflow.log_artifact(os.path.join(models_dir, "confusion_matrix.png"))
        
        # Find misclassified examples
        if config['evaluation'].get('save_errors', True):
            evaluator.find_misclassified(test_paths, all_predictions, all_labels, models_dir)
            mlflow.log_artifact(os.path.join(models_dir, "misclassified_examples.json"))
        
        # Log sample images with predictions to MLflow
        num_image_samples = mlflow_config.get('num_image_samples', 20)
        evaluator.log_sample_images_to_mlflow(
            test_paths, all_predictions, all_labels, all_probs,
            label_to_name, models_dir, num_samples=num_image_samples
        )
        
        # Log sample predictions
        sample_size = min(10, len(test_paths))
        for i in range(sample_size):
            mlflow.log_param(f'sample_{i}_true', label_to_name[test_labels[i]])
            mlflow.log_param(f'sample_{i}_pred', label_to_name[int(all_predictions[i])])
            mlflow.log_metric(f'sample_{i}_confidence', float(all_probs[i][all_predictions[i]]))
        
        logger.info("="*50)
        logger.info("EVALUATION COMPLETE")
        logger.info(f"View results at: {mlflow.get_tracking_uri()}")
        logger.info("="*50)


if __name__ == "__main__":
    run_evaluation()
