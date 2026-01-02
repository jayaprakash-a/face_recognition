"""
Main pipeline script for Face Recognition Network.

This script provides a unified entry point for the entire face recognition workflow:
- Data preparation and organization
- Face detection and extraction
- Model training
- Model evaluation
- Model profiling

Usage:
    # Train a model
    python main.py --mode train --config configs/config.yaml
    
    # Evaluate a trained model
    python main.py --mode eval --config configs/config.yaml --checkpoint models/checkpoints/best_model.pth
    
    # Profile model complexity
    python main.py --mode profile --config configs/config.yaml
    
    # Run full pipeline
    python main.py --mode full --config configs/config.yaml
"""

import argparse
import sys
import os
from pathlib import Path
import torch
from typing import Optional, Dict, Any

from src.utils.config_loader import load_config
from src.utils.device import get_device
from src.data.organize_dataset import organize_dataset
from src.detection.extract_faces import FaceExtractor, extract_faces_from_config
from src.data.dataloader import create_dataloaders_from_config
from src.models.face_recognition_net import FaceRecognitionModel
from src.models.profile_model import ModelProfiler, profile_face_recognition_model
from src.training.train import Trainer
from src.evaluation.evaluate import evaluate_from_config


def setup_directories(config: Dict[str, Any]) -> None:
    """
    Create necessary directories for the pipeline.
    
    Args:
        config: Configuration dictionary.
    """
    dirs = [
        'data/raw',
        'data/processed/train',
        'data/processed/val',
        'data/processed/test',
        'models/checkpoints',
        'logs',
        'logs/evaluation',
        'mlruns'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("✓ Directories created/verified")


def prepare_data(config: Dict[str, Any]) -> None:
    """
    Prepare and organize dataset.
    
    Args:
        config: Configuration dictionary.
    """
    print("\n" + "="*80)
    print("STEP 1: DATA PREPARATION")
    print("="*80)
    
    data_config = config.get_section('data')
    raw_dir = data_config.get('raw_dir', 'data/raw')
    processed_dir = data_config.get('processed_dir', 'data/processed')
    
    if not os.path.exists(raw_dir):
        print(f"⚠ Raw data directory not found: {raw_dir}")
        print("Please add your dataset to the raw directory first.")
        return
    
    # Check if data is already organized
    train_dir = os.path.join(processed_dir, 'train')
    if os.path.exists(train_dir) and os.listdir(train_dir):
        print(f"✓ Processed data already exists in {processed_dir}")
        return
    
    print(f"Organizing dataset from {raw_dir} to {processed_dir}...")
    
    try:
        organize_dataset(
            raw_dir=raw_dir,
            output_dir=processed_dir,
            train_ratio=data_config.get('train_ratio', 0.7),
            val_ratio=data_config.get('val_ratio', 0.15),
            test_ratio=data_config.get('test_ratio', 0.15),
            random_seed=config.get('random_seed', 42)
        )
        print("✓ Data organization complete")
    except Exception as e:
        print(f"✗ Error organizing dataset: {e}")
        raise


def extract_faces(config) -> None:
    """
    Extract faces from dataset images.
    
    Args:
        config: Configuration dictionary.
    """
    print("\n" + "="*80)
    print("STEP 2: FACE EXTRACTION")
    print("="*80)
    
    data_config = config.get_section('data')
    processed_dir = data_config.get('processed_dir', 'data/processed')
    
    # Check if faces already extracted
    train_dir = os.path.join(processed_dir, 'train')
    if os.path.exists(train_dir):
        # Count processed images
        image_count = sum(1 for _ in Path(train_dir).rglob('*.jpg'))
        if image_count > 0:
            print(f"✓ Found {image_count} processed images")
            response = input("Re-extract faces? (y/n): ").lower()
            if response != 'y':
                return
    
    print("Extracting faces from dataset...")
    
    try:
        # Use extract_faces_from_config which handles the extraction internally
        extract_faces_from_config(config_path=str(config.config_path))
        print("✓ Face extraction complete")
    except Exception as e:
        print(f"✗ Error extracting faces: {e}")
        raise


def train_model(config: Dict[str, Any], resume_from: Optional[str] = None, use_mlflow: bool = False) -> str:
    """
    Train the face recognition model.
    
    Args:
        config: Configuration dictionary.
        resume_from: Path to checkpoint to resume from.
        use_mlflow: Whether to use MLflow tracking.
    
    Returns:
        Path to best model checkpoint.
    """
    print("\n" + "="*80)
    print("STEP 3: MODEL TRAINING")
    print("="*80)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    model_config = config.get_section('model')
    model = FaceRecognitionModel(
        num_classes=model_config.get('num_classes', 10),
        dropout=model_config.get('dropout', 0.2)
    )
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Get data loaders
    print("\nLoading datasets...")
    dataloaders = create_dataloaders_from_config(str(config.config_path))
    train_loader = dataloaders['train']
    val_loader = dataloaders['val']
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        checkpoint_dir='models/checkpoints',
        device=str(device),
        use_mlflow=use_mlflow,
        mlflow_experiment='face_recognition'
    )
    
    # Train
    print("\nStarting training...")
    history = trainer.train(resume_from=resume_from)
    
    best_checkpoint = 'models/checkpoints/best_model.pth'
    print(f"\n✓ Training complete")
    print(f"Best checkpoint: {best_checkpoint}")
    
    return best_checkpoint


def evaluate_model(config: Dict[str, Any], checkpoint_path: str) -> Dict[str, Any]:
    """
    Evaluate trained model.
    
    Args:
        config: Configuration dictionary.
        checkpoint_path: Path to model checkpoint.
    
    Returns:
        Evaluation metrics dictionary.
    """
    print("\n" + "="*80)
    print("STEP 4: MODEL EVALUATION")
    print("="*80)
    
    if not os.path.exists(checkpoint_path):
        print(f"✗ Checkpoint not found: {checkpoint_path}")
        return {}
    
    print(f"Evaluating model from: {checkpoint_path}")
    
    # Run evaluation
    metrics = evaluate_from_config(
        config_path=None,  # Using loaded config
        checkpoint_path=checkpoint_path,
        output_dir='logs/evaluation',
        show_progress=True
    )
    
    print("\n✓ Evaluation complete")
    print(f"Results saved to: logs/evaluation/")
    
    return metrics


def profile_model_complexity(config: Dict[str, Any]) -> None:
    """
    Profile model computational complexity.
    
    Args:
        config: Configuration dictionary.
    """
    print("\n" + "="*80)
    print("STEP 5: MODEL PROFILING")
    print("="*80)
    
    # Create model
    model_config = config.get_section('model')
    model = FaceRecognitionModel(
        num_classes=model_config.get('num_classes', 10),
        dropout=model_config.get('dropout', 0.2)
    )
    
    # Get input size
    data_config = config.get_section('data')
    image_size = tuple(data_config.get('image_size', [112, 112]))
    input_size = (3, *image_size)
    
    print(f"Profiling model with input size: {input_size}")
    
    # Profile using ModelProfiler
    profiler = ModelProfiler(model)
    results = profiler.profile(input_size=input_size)
    
    # Save report
    output_file = 'logs/model_profile.txt'
    profiler.save_report(output_file, format='txt')
    
    print("\n✓ Model profiling complete")
    print(f"Profile saved to: {output_file}")
    print(f"\nModel Complexity:")
    print(f"  Parameters: {results['params_millions']:.2f}M")
    print(f"  MACs: {results['macs_gmacs']:.2f} GMACs")


def run_full_pipeline(config: Dict[str, Any], use_mlflow: bool = False) -> None:
    """
    Run the complete pipeline from data preparation to evaluation.
    
    Args:
        config: Configuration dictionary.
        use_mlflow: Whether to use MLflow tracking.
    """
    print("\n" + "="*80)
    print("RUNNING FULL PIPELINE")
    print("="*80)
    
    # Setup
    setup_directories(config)
    
    # Data preparation
    prepare_data(config)
    
    # Face extraction
    extract_faces(config)
    
    # Training
    checkpoint_path = train_model(config, use_mlflow=use_mlflow)
    
    # Evaluation
    evaluate_model(config, checkpoint_path)
    
    # Profiling
    profile_model_complexity(config)
    
    print("\n" + "="*80)
    print("✓ FULL PIPELINE COMPLETE")
    print("="*80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Face Recognition Network Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python main.py --mode train --config configs/config.yaml
  
  # Train with MLflow tracking
  python main.py --mode train --config configs/config.yaml --mlflow
  
  # Resume training
  python main.py --mode train --config configs/config.yaml --resume models/checkpoints/checkpoint_epoch_10.pth
  
  # Evaluate a model
  python main.py --mode eval --config configs/config.yaml --checkpoint models/checkpoints/best_model.pth
  
  # Profile model complexity
  python main.py --mode profile --config configs/config.yaml
  
  # Run full pipeline
  python main.py --mode full --config configs/config.yaml
  
  # Prepare data only
  python main.py --mode prepare --config configs/config.yaml
  
  # Extract faces only
  python main.py --mode extract --config configs/config.yaml
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train', 'eval', 'profile', 'full', 'prepare', 'extract'],
        help='Pipeline mode to run'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file (default: configs/config.yaml)'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint (for eval mode)'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    
    parser.add_argument(
        '--mlflow',
        action='store_true',
        help='Enable MLflow experiment tracking'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu, default: auto-detect)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"✗ Configuration file not found: {args.config}")
        print("Please create a configuration file or specify a valid path.")
        sys.exit(1)
    except Exception as e:
        print(f"✗ Error loading configuration: {e}")
        sys.exit(1)
    
    print("✓ Configuration loaded")
    
    # Override device if specified
    if args.device:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    
    # Run selected mode
    try:
        if args.mode == 'prepare':
            setup_directories(config)
            prepare_data(config)
        
        elif args.mode == 'extract':
            extract_faces(config)
        
        elif args.mode == 'train':
            setup_directories(config)
            train_model(config, resume_from=args.resume, use_mlflow=args.mlflow)
        
        elif args.mode == 'eval':
            checkpoint = args.checkpoint or 'models/checkpoints/best_model.pth'
            evaluate_model(config, checkpoint)
        
        elif args.mode == 'profile':
            profile_model_complexity(config)
        
        elif args.mode == 'full':
            run_full_pipeline(config, use_mlflow=args.mlflow)
        
        print("\n✓ Pipeline completed successfully")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
