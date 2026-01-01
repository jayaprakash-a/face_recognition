"""Main pipeline orchestrator for face recognition system"""

import argparse
import logging
from src.utils import load_config, setup_logging
from src.face_detection import run_face_detection
from src.face_clustering import run_face_clustering
from src.face_recognition import run_face_recognition_training
from src.evaluation import run_evaluation


def run_full_pipeline(config_path: str = "config/config.yaml"):
    """
    Run the complete face recognition pipeline.
    
    Args:
        config_path: Path to configuration file
    """
    config = load_config(config_path)
    logger = setup_logging(config)
    
    logger.info("="*60)
    logger.info("STARTING FULL FACE RECOGNITION PIPELINE")
    logger.info("="*60)
    
    # Step 1: Face Detection
    logger.info("\n" + "="*60)
    logger.info("STEP 1: FACE DETECTION")
    logger.info("="*60)
    run_face_detection(config_path)
    
    # Step 2: Face Clustering
    logger.info("\n" + "="*60)
    logger.info("STEP 2: FACE CLUSTERING")
    logger.info("="*60)
    run_face_clustering(config_path)
    
    # Step 3: Face Recognition Training
    logger.info("\n" + "="*60)
    logger.info("STEP 3: FACE RECOGNITION TRAINING")
    logger.info("="*60)
    run_face_recognition_training(config_path)
    
    # Step 4: Model Evaluation
    logger.info("\n" + "="*60)
    logger.info("STEP 4: MODEL EVALUATION")
    logger.info("="*60)
    run_evaluation(config_path)
    
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETE!")
    logger.info("="*60)


def main():
    """Main entry point with CLI arguments"""
    parser = argparse.ArgumentParser(
        description="Face Recognition System - Automated pipeline for family photo recognition"
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file (default: config/config.yaml)'
    )
    
    parser.add_argument(
        '--step',
        type=str,
        choices=['detect', 'cluster', 'train', 'evaluate', 'full'],
        default='full',
        help='Pipeline step to run (default: full)'
    )
    
    args = parser.parse_args()
    
    # Run selected step
    if args.step == 'detect':
        run_face_detection(args.config)
    elif args.step == 'cluster':
        run_face_clustering(args.config)
    elif args.step == 'train':
        run_face_recognition_training(args.config)
    elif args.step == 'evaluate':
        run_evaluation(args.config)
    else:  # full
        run_full_pipeline(args.config)


if __name__ == "__main__":
    main()
