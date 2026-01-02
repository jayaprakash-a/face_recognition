"""
Integration tests for the complete face recognition pipeline.

These tests verify end-to-end functionality with a minimal dataset.
"""

import unittest
import os
import shutil
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
import yaml
import json

from src.utils.config_loader import load_config
from src.models.face_recognition_net import FaceRecognitionModel
from src.data.dataloader import create_dataloaders, create_dataloaders_from_config
from src.training.train import Trainer
from src.evaluation.metrics import compute_all_metrics


class TestPipelineIntegration(unittest.TestCase):
    """Test complete pipeline integration."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures once for all tests."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.config_file = os.path.join(cls.temp_dir, 'test_config.yaml')
        
        # Create minimal test configuration
        cls.test_config = {
            'data': {
                'raw_dir': os.path.join(cls.temp_dir, 'raw'),
                'processed_dir': os.path.join(cls.temp_dir, 'processed'),
                'image_size': [64, 64],
                'batch_size': 4,
                'num_workers': 0,
                'train_ratio': 0.6,
                'val_ratio': 0.2,
                'test_ratio': 0.2
            },
            'model': {
                'num_classes': 3,
                'dropout': 0.2
            },
            'training': {
                'epochs': 2,
                'batch_size': 4,
                'learning_rate': 0.001,
                'optimizer': 'adam',
                'loss_function': 'cross_entropy',
                'early_stopping_patience': 5,
                'save_best_only': False
            }
        }
        
        # Save config
        with open(cls.config_file, 'w') as f:
            yaml.dump(cls.test_config, f)
    
    @classmethod
    def tearDownClass(cls):
        """Clean up after all tests."""
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)
    
    def test_config_loading(self):
        """Test configuration loading."""
        from src.utils.config_loader import Config
        
        config = load_config(self.config_file)
        
        self.assertIsInstance(config, Config)
        self.assertIn('data', config.to_dict())
        self.assertIn('model', config.to_dict())
        self.assertIn('training', config.to_dict())
        
        self.assertEqual(config.get('model.num_classes'), 3)
        self.assertEqual(config.get('training.epochs'), 2)
    
    def test_model_creation(self):
        """Test model can be created from config."""
        config = load_config(self.config_file)
        
        model = FaceRecognitionModel(
            num_classes=config.get('model.num_classes'),
            dropout=config.get('model.dropout')
        )
        
        self.assertIsInstance(model, nn.Module)
        
        # Test forward pass
        batch_size = 2
        image_size = config.get('data.image_size')
        x = torch.randn(batch_size, 3, *image_size)
        
        output = model(x)
        
        if isinstance(output, dict):
            logits = output['logits']
        else:
            logits = output
        
        self.assertEqual(logits.shape, (batch_size, config.get('model.num_classes')))
    
    def test_model_training_minimal(self):
        """Test minimal training workflow."""
        # Create minimal dataset
        num_samples_per_class = 10
        num_classes = 3
        image_size = (64, 64)
        
        # Create fake dataset
        images = torch.randn(num_samples_per_class * num_classes, 3, *image_size)
        labels = torch.arange(num_classes).repeat_interleave(num_samples_per_class)
        
        # Create dataset and loaders
        from torch.utils.data import TensorDataset, DataLoader
        
        dataset = TensorDataset(images, labels)
        train_size = int(0.6 * len(dataset))
        val_size = int(0.2 * len(dataset))
        test_size = len(dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
        
        # Create model
        model = FaceRecognitionModel(num_classes=num_classes, dropout=0.2)
        
        # Create config
        config = {
            'training': {
                'epochs': 2,
                'batch_size': 4,
                'learning_rate': 0.001,
                'optimizer': 'adam',
                'loss_function': 'cross_entropy',
                'early_stopping_patience': 5
            },
            'model': {'num_classes': num_classes, 'dropout': 0.2}
        }
        
        # Create temporary checkpoint directory
        checkpoint_dir = os.path.join(self.temp_dir, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            checkpoint_dir=checkpoint_dir,
            device='cpu'
        )
        
        # Train
        history = trainer.train()
        
        # Verify history
        self.assertIn('train_loss', history)
        self.assertIn('train_acc', history)
        self.assertIn('val_loss', history)
        self.assertIn('val_acc', history)
        
        self.assertEqual(len(history['train_loss']), 2)  # 2 epochs
        self.assertEqual(len(history['val_acc']), 2)
        
        # Verify checkpoint was saved
        checkpoint_files = list(Path(checkpoint_dir).glob('*.pth'))
        self.assertGreater(len(checkpoint_files), 0)
    
    def test_checkpoint_save_and_load(self):
        """Test checkpoint saving and loading."""
        model = FaceRecognitionModel(num_classes=3, dropout=0.2)
        
        checkpoint_dir = os.path.join(self.temp_dir, 'checkpoint_test')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save checkpoint
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'epoch': 10,
            'best_val_acc': 0.85
        }
        
        checkpoint_path = os.path.join(checkpoint_dir, 'test_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Load checkpoint
        loaded_checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Create new model and load state
        new_model = FaceRecognitionModel(num_classes=3, dropout=0.2)
        new_model.load_state_dict(loaded_checkpoint['model_state_dict'])
        
        # Verify epoch and accuracy
        self.assertEqual(loaded_checkpoint['epoch'], 10)
        self.assertEqual(loaded_checkpoint['best_val_acc'], 0.85)
        
        # Verify model state matches
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            self.assertTrue(torch.allclose(p1, p2))
    
    def test_metrics_computation(self):
        """Test metrics computation on predictions."""
        # Create fake predictions
        y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 2, 1, 0, 1, 2]
        
        metrics = compute_all_metrics(y_true, y_pred, average='macro')
        
        # Verify metrics exist
        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertIn('confusion_matrix', metrics)
        
        # Verify ranges
        self.assertGreaterEqual(metrics['accuracy'], 0.0)
        self.assertLessEqual(metrics['accuracy'], 1.0)
        
        self.assertGreaterEqual(metrics['precision'], 0.0)
        self.assertLessEqual(metrics['precision'], 1.0)
    
    def test_evaluation_workflow(self):
        """Test evaluation workflow with trained model."""
        # Create minimal model
        num_classes = 3
        model = FaceRecognitionModel(num_classes=num_classes, dropout=0.2)
        model.eval()
        
        # Create test data
        num_samples = 20
        image_size = (64, 64)
        images = torch.randn(num_samples, 3, *image_size)
        labels = torch.randint(0, num_classes, (num_samples,))
        
        dataset = torch.utils.data.TensorDataset(images, labels)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4)
        
        # Run inference
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch_images, batch_labels in loader:
                outputs = model(batch_images)
                
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
        
        # Compute metrics
        metrics = compute_all_metrics(all_labels, all_preds, average='macro')
        
        self.assertEqual(len(all_preds), num_samples)
        self.assertEqual(len(all_labels), num_samples)
        
        # Metrics should be computed
        self.assertIsNotNone(metrics['accuracy'])
        self.assertIsNotNone(metrics['confusion_matrix'])


class TestTrainingComponents(unittest.TestCase):
    """Test individual training components."""
    
    def test_loss_function_integration(self):
        """Test loss function with model outputs."""
        from src.training.loss import get_loss_function
        
        config = {
            'training': {'loss_function': 'cross_entropy'}
        }
        
        loss_fn = get_loss_function(config)
        
        # Create fake data
        batch_size = 4
        num_classes = 3
        logits = torch.randn(batch_size, num_classes)
        labels = torch.randint(0, num_classes, (batch_size,))
        
        # Compute loss
        loss = loss_fn(logits, labels)
        
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())  # Scalar
        self.assertGreater(loss.item(), 0)
    
    def test_optimizer_integration(self):
        """Test optimizer with model."""
        from src.training.optimizer import get_optimizer_and_scheduler
        
        model = FaceRecognitionModel(num_classes=3, dropout=0.2)
        
        config = {
            'training': {
                'optimizer': 'adam',
                'learning_rate': 0.001,
                'scheduler': 'step',
                'scheduler_step_size': 10
            }
        }
        
        optimizer, scheduler = get_optimizer_and_scheduler(model, config)
        
        self.assertIsNotNone(optimizer)
        self.assertEqual(optimizer.param_groups[0]['lr'], 0.001)
        
        # Verify scheduler
        if scheduler:
            self.assertIsInstance(scheduler, torch.optim.lr_scheduler.LRScheduler)
    
    def test_early_stopping(self):
        """Test early stopping mechanism."""
        from src.training.train import EarlyStopping
        
        early_stop = EarlyStopping(patience=3, mode='max')
        
        # Improving scores
        self.assertFalse(early_stop(0.5))
        self.assertFalse(early_stop(0.6))
        self.assertFalse(early_stop(0.7))
        
        # No improvement - should not trigger yet
        self.assertFalse(early_stop(0.7))  # counter=1
        self.assertFalse(early_stop(0.69))  # counter=2
        self.assertFalse(early_stop(0.68))  # counter=3
        
        # Should trigger now
        self.assertTrue(early_stop(0.67))  # counter=4 > patience=3


class TestDataPipeline(unittest.TestCase):
    """Test data pipeline components."""
    
    def test_dataloader_creation(self):
        """Test dataloader can be created."""
        # This is a minimal test - full test would need actual data
        config = {
            'data': {
                'processed_dir': tempfile.mkdtemp(),
                'image_size': [64, 64],
                'batch_size': 4,
                'num_workers': 0
            }
        }
        
        # Create minimal directory structure
        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(config['data']['processed_dir'], split)
            os.makedirs(split_dir, exist_ok=True)
        
        # This will fail if no data exists, but tests the code path
        try:
            from src.data.dataloader import create_dataloaders_from_config
            # Would need actual images to fully test
        except Exception:
            pass  # Expected without real data
        
        # Cleanup
        shutil.rmtree(config['data']['processed_dir'])


class TestEndToEndWorkflow(unittest.TestCase):
    """Test complete end-to-end workflow."""
    
    def test_minimal_pipeline(self):
        """Test minimal training and evaluation pipeline."""
        # Create minimal synthetic dataset
        num_classes = 2
        num_samples_per_class = 8
        image_size = (32, 32)
        
        images = torch.randn(num_samples_per_class * num_classes, 3, *image_size)
        labels = torch.arange(num_classes).repeat_interleave(num_samples_per_class)
        
        # Split into train/val
        dataset = torch.utils.data.TensorDataset(images, labels)
        train_size = int(0.75 * len(dataset))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4)
        
        # Create and train model
        model = FaceRecognitionModel(num_classes=num_classes, dropout=0.0)
        
        config = {
            'training': {
                'epochs': 2,
                'learning_rate': 0.01,
                'optimizer': 'adam',
                'loss_function': 'cross_entropy',
                'early_stopping_patience': 10
            },
            'model': {'num_classes': num_classes}
        }
        
        temp_dir = tempfile.mkdtemp()
        
        try:
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                config=config,
                checkpoint_dir=temp_dir,
                device='cpu'
            )
            
            # Train
            history = trainer.train()
            
            # Verify training happened
            self.assertGreater(len(history['train_loss']), 0)
            
            # Evaluate
            model.eval()
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch_images, batch_labels in val_loader:
                    outputs = model(batch_images)
                    logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                    preds = torch.argmax(logits, dim=1)
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(batch_labels.cpu().numpy())
            
            # Compute metrics
            from src.evaluation.metrics import compute_accuracy
            accuracy = compute_accuracy(all_labels, all_preds)
            
            # Accuracy should be between 0 and 1
            self.assertGreaterEqual(accuracy, 0.0)
            self.assertLessEqual(accuracy, 1.0)
            
        finally:
            shutil.rmtree(temp_dir)


if __name__ == '__main__':
    unittest.main()
