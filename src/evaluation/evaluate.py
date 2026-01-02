"""
Evaluation script for face recognition model.

This script loads a trained model, runs inference on a test dataset,
and computes evaluation metrics.
"""

import os
import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import numpy as np
from tqdm import tqdm

from src.models.face_recognition_net import FaceRecognitionModel
from src.data.dataloader import create_dataloaders_from_config
from src.evaluation.metrics import compute_all_metrics, print_metrics_report, compute_per_class_metrics
from src.utils.config_loader import load_config
from src.utils.device import get_device


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    device: torch.device
) -> Tuple[nn.Module, Dict]:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file.
        model: Model instance to load weights into.
        device: Device to load model onto.
    
    Returns:
        Tuple of (loaded model, checkpoint metadata).
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    metadata = {
        'epoch': checkpoint.get('epoch', -1),
        'best_val_acc': checkpoint.get('best_val_acc', -1),
        'num_classes': checkpoint.get('num_classes', -1)
    }
    
    return model, metadata


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    show_progress: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on dataset and collect predictions.
    
    Args:
        model: Trained model.
        dataloader: DataLoader for test set.
        device: Device to run inference on.
        show_progress: Whether to show progress bar.
    
    Returns:
        Tuple of (true_labels, predicted_labels, prediction_probabilities).
    """
    model.eval()
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    iterator = tqdm(dataloader, desc="Evaluating") if show_progress else dataloader
    
    for batch in iterator:
        # Handle both tuple and dict batch formats
        if isinstance(batch, dict):
            images = batch['image'].to(device)
            labels = batch['label']
        else:
            images, labels = batch
            images = images.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Get predictions
        if isinstance(outputs, dict) and 'logits' in outputs:
            logits = outputs['logits']
        else:
            logits = outputs
        
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        
        # Move to CPU and collect
        all_labels.extend(labels.cpu().numpy() if torch.is_tensor(labels) else labels)
        all_preds.extend(predictions.cpu().numpy())
        all_probs.extend(probabilities.cpu().numpy())
    
    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )


def save_evaluation_results(
    metrics: Dict,
    per_class_metrics: Dict,
    output_dir: str,
    metadata: Optional[Dict] = None
) -> None:
    """
    Save evaluation results to files.
    
    Args:
        metrics: Dictionary of overall metrics.
        per_class_metrics: Dictionary of per-class metrics.
        output_dir: Directory to save results.
        metadata: Optional metadata (epoch, checkpoint info, etc.).
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save metrics as JSON
    metrics_file = os.path.join(output_dir, 'metrics.json')
    
    # Convert numpy arrays to lists for JSON serialization
    json_metrics = {
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1_score': float(metrics['f1_score']),
        'confusion_matrix': metrics['confusion_matrix'].tolist(),
        'per_class_metrics': per_class_metrics
    }
    
    if metadata:
        json_metrics['metadata'] = metadata
    
    with open(metrics_file, 'w') as f:
        json.dump(json_metrics, f, indent=2)
    
    # Save text report
    report_file = os.path.join(output_dir, 'evaluation_report.txt')
    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Face Recognition Model Evaluation Report\n")
        f.write("=" * 80 + "\n\n")
        
        if metadata:
            f.write("Checkpoint Information:\n")
            for key, value in metadata.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
        
        f.write(f"Overall Metrics:\n")
        f.write(f"  Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"  Precision: {metrics['precision']:.4f}\n")
        f.write(f"  Recall:    {metrics['recall']:.4f}\n")
        f.write(f"  F1 Score:  {metrics['f1_score']:.4f}\n\n")
        
        f.write("Confusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']) + "\n\n")
        
        f.write("Classification Report:\n")
        f.write(metrics['classification_report'] + "\n\n")
        
        f.write("Per-Class Metrics:\n")
        for class_name, class_metrics in per_class_metrics.items():
            f.write(f"\n  Class: {class_name}\n")
            f.write(f"    Precision: {class_metrics['precision']:.4f}\n")
            f.write(f"    Recall:    {class_metrics['recall']:.4f}\n")
            f.write(f"    F1 Score:  {class_metrics['f1_score']:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"\nEvaluation results saved to: {output_dir}")
    print(f"  - Metrics JSON: {metrics_file}")
    print(f"  - Text Report:  {report_file}")


def evaluate_from_config(
    config_path: str,
    checkpoint_path: str,
    output_dir: Optional[str] = None,
    show_progress: bool = True
) -> Dict:
    """
    Run evaluation using configuration file.
    
    Args:
        config_path: Path to config YAML file.
        checkpoint_path: Path to model checkpoint.
        output_dir: Directory to save results (default: logs/evaluation).
        show_progress: Whether to show progress bar.
    
    Returns:
        Dictionary of evaluation metrics.
    """
    # Load configuration
    config = load_config(config_path)
    
    # Set output directory
    if output_dir is None:
        output_dir = os.path.join('logs', 'evaluation')
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    model = FaceRecognitionModel(
        num_classes=config.get('model.num_classes'),
        dropout=config.get('model.dropout')
    )
    
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    model, metadata = load_checkpoint(checkpoint_path, model, device)
    print(f"Loaded model from epoch {metadata['epoch']}")
    
    # Get test dataloader
    print("Loading test dataset...")
    dataloaders = create_dataloaders_from_config(config_path)
    test_loader = dataloaders['test']
    print(f"Test set size: {len(test_loader.dataset)} samples")
    
    # Run evaluation
    print("\nRunning evaluation...")
    y_true, y_pred, y_probs = evaluate_model(model, test_loader, device, show_progress)
    
    # Compute metrics
    print("\nComputing metrics...")
    
    # Get class names from dataset if available
    target_names = None
    if hasattr(test_loader.dataset, 'classes'):
        target_names = test_loader.dataset.classes
    
    metrics = compute_all_metrics(y_true, y_pred, average='weighted', target_names=target_names)
    per_class_metrics = compute_per_class_metrics(y_true, y_pred, target_names=target_names)
    
    # Print results
    print_metrics_report(metrics, title="Face Recognition Model Evaluation")
    
    # Save results
    save_evaluation_results(metrics, per_class_metrics, output_dir, metadata)
    
    return metrics


def main():
    """Main evaluation entry point."""
    parser = argparse.ArgumentParser(description="Evaluate face recognition model")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='logs/evaluation',
        help='Directory to save evaluation results'
    )
    parser.add_argument(
        '--no-progress',
        action='store_true',
        help='Disable progress bar'
    )
    
    args = parser.parse_args()
    
    # Run evaluation
    evaluate_from_config(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        show_progress=not args.no_progress
    )


if __name__ == '__main__':
    main()
