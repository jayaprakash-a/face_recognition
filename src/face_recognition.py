"""Face recognition model training module"""

import os
import logging
from typing import Dict, Any, Tuple, List
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
from tqdm import tqdm
import json
import mlflow
import mlflow.pytorch

from .utils import load_config, get_image_paths, ensure_dir


class FaceDataset(Dataset):
    """Dataset for face recognition training"""
    
    def __init__(self, image_paths: List[str], labels: List[int], 
                 transform=None, augment=False):
        """
        Initialize dataset.
        
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels
            transform: Image transformations
            augment: Whether to apply data augmentation
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.augment = augment
        
        if augment:
            self.augmentation = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = Image.open(self.image_paths[idx]).convert('RGB')
        
        # Apply augmentation
        if self.augment:
            image = self.augmentation(image)
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label


class FaceRecognitionTrainer:
    """Face recognition model trainer"""
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
            logger: Logger instance
        """
        self.config = config
        self.logger = logger
        self.training_config = config['training']
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Using device: {self.device}")
        
        # Image transformations
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def load_dataset(self, data_dir: str) -> Tuple[List[str], List[int], Dict[int, str]]:
        """
        Load dataset from clustered directory.
        
        Args:
            data_dir: Directory containing clustered faces
            
        Returns:
            Tuple of (image_paths, labels, label_to_name mapping)
        """
        self.logger.info(f"Loading dataset from {data_dir}")
        
        image_paths = []
        labels = []
        label_to_name = {}
        
        # Get all identity directories
        identity_dirs = [d for d in os.listdir(data_dir) 
                        if os.path.isdir(os.path.join(data_dir, d)) and d != "noise"]
        
        identity_dirs.sort()  # Ensure consistent ordering
        
        min_images = self.training_config.get('min_images_per_identity', 10)
        
        label_id = 0
        for identity_name in identity_dirs:
            identity_dir = os.path.join(data_dir, identity_name)
            identity_images = get_image_paths(identity_dir)
            
            # Filter identities with too few images
            if len(identity_images) < min_images:
                self.logger.debug(f"Skipping {identity_name}: only {len(identity_images)} images")
                continue
            
            # Add to dataset
            image_paths.extend(identity_images)
            labels.extend([label_id] * len(identity_images))
            label_to_name[label_id] = identity_name
            
            self.logger.debug(f"Loaded {len(identity_images)} images for {identity_name} (label {label_id})")
            label_id += 1
        
        self.logger.info(f"Loaded {len(image_paths)} images from {len(label_to_name)} identities")
        
        return image_paths, labels, label_to_name
    
    def split_dataset(self, image_paths: List[str], labels: List[int]) -> Tuple:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            image_paths: List of image paths
            labels: List of labels
            
        Returns:
            Tuple of (train_paths, train_labels, val_paths, val_labels, test_paths, test_labels)
        """
        # Convert to numpy arrays
        image_paths = np.array(image_paths)
        labels = np.array(labels)
        
        # Get split ratios
        train_ratio = self.training_config['train_split']
        val_ratio = self.training_config['val_split']
        
        # Stratified split by identity
        unique_labels = np.unique(labels)
        
        train_paths, train_labels = [], []
        val_paths, val_labels = [], []
        test_paths, test_labels = [], []
        
        for label in unique_labels:
            label = int(label)
            # Get all images for this identity
            label_mask = labels == label
            label_images = image_paths[label_mask]
            label_count = len(label_images)
            
            # Shuffle
            indices = np.random.permutation(label_count)
            label_images = label_images[indices]
            
            # Split
            train_end = int(label_count * train_ratio)
            val_end = train_end + int(label_count * val_ratio)
            
            train_paths.extend(label_images[:train_end])
            train_labels.extend([label] * train_end)
            
            val_paths.extend(label_images[train_end:val_end])
            val_labels.extend([label] * (val_end - train_end))
            
            test_paths.extend(label_images[val_end:])
            test_labels.extend([label] * (label_count - val_end))
        
        self.logger.info(f"Split: {len(train_paths)} train, {len(val_paths)} val, {len(test_paths)} test")
        
        return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels
    
    def create_dataloaders(self, train_paths, train_labels, val_paths, val_labels) -> Tuple:
        """
        Create data loaders.
        
        Args:
            train_paths: Training image paths
            train_labels: Training labels
            val_paths: Validation image paths
            val_labels: Validation labels
            
        Returns:
            Tuple of (train_loader, val_loader)
        """
        batch_size = self.training_config['batch_size']
        augment = self.training_config['augmentation']['enabled']
        
        # Create datasets
        train_dataset = FaceDataset(train_paths, train_labels, 
                                   self.transform, augment=augment)
        val_dataset = FaceDataset(val_paths, val_labels, 
                                 self.transform, augment=False)
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                               shuffle=False, num_workers=4)
        
        return train_loader, val_loader
    
    def train_model(self, num_classes: int, train_loader, val_loader, 
                   save_dir: str, label_to_name: Dict[int, str]) -> Dict[str, Any]:
        """
        Train face recognition model with MLflow tracking.
        
        Args:
            num_classes: Number of identities
            train_loader: Training data loader
            val_loader: Validation data loader
            save_dir: Directory to save model
            label_to_name: Mapping of label IDs to identity names
            
        Returns:
            Training history
        """
        self.logger.info("Initializing model...")
        
        # Load pretrained FaceNet and modify classifier
        model = InceptionResnetV1(pretrained='vggface2', classify=False)
        
        # Add classification layer
        model.logits = nn.Linear(512, num_classes)
        model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), 
                              lr=self.training_config['learning_rate'])
        
        # Training loop
        num_epochs = self.training_config['epochs']
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        best_val_acc = 0.0
        
        # Log hyperparameters to MLflow
        mlflow.log_params({
            'num_classes': num_classes,
            'num_identities': len(label_to_name),
            'epochs': num_epochs,
            'batch_size': self.training_config['batch_size'],
            'learning_rate': self.training_config['learning_rate'],
            'train_split': self.training_config['train_split'],
            'val_split': self.training_config['val_split'],
            'test_split': self.training_config['test_split'],
            'augmentation_enabled': self.training_config['augmentation']['enabled'],
            'device': str(self.device)
        })
        
        for epoch in range(num_epochs):
            self.logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for images, labels in tqdm(train_loader, desc="Training"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                embeddings = model(images)
                outputs = model.logits(embeddings)
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Statistics
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            train_loss /= len(train_loader)
            train_acc = 100. * train_correct / train_total
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in tqdm(val_loader, desc="Validation"):
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    embeddings = model(images)
                    outputs = model.logits(embeddings)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            
            val_loss /= len(val_loader)
            val_acc = 100. * val_correct / val_total
            
            # Log results
            self.logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            self.logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Log metrics to MLflow
            mlflow.log_metrics({
                'train_loss': train_loss,
                'train_accuracy': train_acc,
                'val_loss': val_loss,
                'val_accuracy': val_acc
            }, step=epoch)
            
            # Save history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_path = os.path.join(save_dir, "best_model.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                }, model_path)
                self.logger.info(f"Saved best model with val_acc: {val_acc:.2f}%")
                
                # Log best model to MLflow
                mlflow.log_metric('best_val_accuracy', val_acc)
        
        # Log final model to MLflow
        mlflow.pytorch.log_model(model, "model")
        
        # Log model file as artifact
        mlflow.log_artifact(os.path.join(save_dir, "best_model.pth"))
        
        return history


def run_face_recognition_training(config_path: str = "config/config.yaml") -> None:
    """
    Run face recognition training pipeline with MLflow tracking.
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    from .utils import setup_logging
    logger = setup_logging(config)
    
    logger.info("="*50)
    logger.info("STARTING FACE RECOGNITION TRAINING")
    logger.info("="*50)
    
    # Set MLflow tracking URI and experiment
    mlflow_config = config.get('mlflow', {})
    tracking_uri = mlflow_config.get('tracking_uri', 'mlruns')
    experiment_name = mlflow_config.get('experiment_name', 'face_recognition')
    
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    # Start MLflow run
    with mlflow.start_run(run_name=mlflow_config.get('run_name', 'training_run')):
        logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
        logger.info(f"MLflow experiment: {experiment_name}")
        logger.info(f"MLflow run ID: {mlflow.active_run().info.run_id}")
        
        # Initialize trainer
        trainer = FaceRecognitionTrainer(config, logger)
        
        # Get paths
        data_dir = config['paths']['clustered_faces']
        models_dir = config['paths']['models']
        ensure_dir(models_dir)
        
        # Load dataset
        image_paths, labels, label_to_name = trainer.load_dataset(data_dir)
        
        if len(image_paths) == 0:
            logger.error("No training data found!")
            return
        
        # Log dataset info to MLflow
        mlflow.log_param('total_images', len(image_paths))
        mlflow.log_param('num_identities', len(label_to_name))
        
        # Save label mapping
        label_map_path = os.path.join(models_dir, "label_mapping.json")
        with open(label_map_path, 'w') as f:
            json.dump(label_to_name, f, indent=2)
        logger.info(f"Saved label mapping to {label_map_path}")
        mlflow.log_artifact(label_map_path)
        
        # Split dataset
        train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = \
            trainer.split_dataset(image_paths, labels)
        
        # Log split sizes
        mlflow.log_params({
            'train_size': len(train_paths),
            'val_size': len(val_paths),
            'test_size': len(test_paths)
        })
        
        # Save test set for evaluation
        test_data = {
            'image_paths': test_paths,
            'labels': test_labels
        }
        test_data_path = os.path.join(models_dir, "test_data.json")
        with open(test_data_path, 'w') as f:
            json.dump(test_data, f, indent=2)
        
        # Create dataloaders
        train_loader, val_loader = trainer.create_dataloaders(
            train_paths, train_labels, val_paths, val_labels
        )
        
        # Train model
        num_classes = len(label_to_name)
        history = trainer.train_model(num_classes, train_loader, val_loader, 
                                     models_dir, label_to_name)
        
        # Save training history
        history_path = os.path.join(models_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        mlflow.log_artifact(history_path)
        
        logger.info("="*50)
        logger.info("TRAINING COMPLETE")
        logger.info(f"View results at: {mlflow.get_tracking_uri()}")
        logger.info("="*50)


if __name__ == "__main__":
    run_face_recognition_training()
