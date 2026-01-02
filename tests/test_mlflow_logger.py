"""
Unit tests for MLflow logger module.
"""

import unittest
import os
import shutil
import tempfile
import torch
import torch.nn as nn
from pathlib import Path
import json

from src.utils.mlflow_logger import MLflowLogger, log_model_summary, auto_log_training


class SimpleModel(nn.Module):
    """Simple model for testing."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
    
    def forward(self, x):
        return self.fc(x)


class TestMLflowLogger(unittest.TestCase):
    """Test MLflow logger functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary directory for MLflow runs
        self.temp_dir = tempfile.mkdtemp()
        self.tracking_uri = os.path.join(self.temp_dir, 'mlruns')
        os.makedirs(self.tracking_uri, exist_ok=True)
        
    def tearDown(self):
        """Clean up after tests."""
        # Remove temporary directory
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_logger_initialization(self):
        """Test MLflow logger initialization."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        self.assertIsNotNone(logger)
        self.assertEqual(logger.experiment_name, 'test_experiment')
        self.assertIsNotNone(logger.experiment_id)
    
    def test_start_and_end_run(self):
        """Test starting and ending runs."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        # Start run
        run = logger.start_run(run_name='test_run')
        self.assertIsNotNone(run)
        self.assertIsNotNone(logger.get_run_id())
        
        # End run
        logger.end_run()
        self.assertIsNone(logger.active_run)
    
    def test_log_param(self):
        """Test logging single parameter."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        # Log parameter
        try:
            logger.log_param('learning_rate', 0.001)
            logger.log_param('batch_size', 32)
        except Exception as e:
            self.fail(f"log_param raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_params(self):
        """Test logging multiple parameters."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        params = {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 10,
            'optimizer': 'adam'
        }
        
        try:
            logger.log_params(params)
        except Exception as e:
            self.fail(f"log_params raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_metric(self):
        """Test logging single metric."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        try:
            logger.log_metric('train_loss', 0.5, step=1)
            logger.log_metric('val_acc', 0.85, step=1)
        except Exception as e:
            self.fail(f"log_metric raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_metrics(self):
        """Test logging multiple metrics."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        metrics = {
            'train_loss': 0.5,
            'val_loss': 0.6,
            'train_acc': 0.80,
            'val_acc': 0.75
        }
        
        try:
            logger.log_metrics(metrics, step=1)
        except Exception as e:
            self.fail(f"log_metrics raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_artifact(self):
        """Test logging artifact."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        # Create a temporary file
        temp_file = os.path.join(self.temp_dir, 'test_artifact.txt')
        with open(temp_file, 'w') as f:
            f.write('test content')
        
        try:
            logger.log_artifact(temp_file)
        except Exception as e:
            self.fail(f"log_artifact raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_dict(self):
        """Test logging dictionary as JSON."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        test_dict = {
            'key1': 'value1',
            'key2': 123,
            'key3': [1, 2, 3]
        }
        
        try:
            logger.log_dict(test_dict, 'test_dict.json')
        except Exception as e:
            self.fail(f"log_dict raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_config_dict(self):
        """Test logging configuration dictionary."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        config = {
            'model': {'num_classes': 10, 'dropout': 0.2},
            'training': {'epochs': 100, 'batch_size': 32}
        }
        
        try:
            logger.log_config(config)
        except Exception as e:
            self.fail(f"log_config raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_config_file(self):
        """Test logging configuration from file."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        # Create config file
        config_file = os.path.join(self.temp_dir, 'test_config.json')
        config = {
            'model': {'num_classes': 10},
            'training': {'epochs': 100}
        }
        with open(config_file, 'w') as f:
            json.dump(config, f)
        
        logger.start_run()
        
        try:
            logger.log_config(config_file)
        except Exception as e:
            self.fail(f"log_config with file raised an exception: {e}")
        
        logger.end_run()
    
    def test_set_tags(self):
        """Test setting tags."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        tags = {
            'framework': 'pytorch',
            'task': 'classification'
        }
        
        try:
            logger.set_tags(tags)
            logger.set_tag('version', '1.0')
        except Exception as e:
            self.fail(f"set_tags raised an exception: {e}")
        
        logger.end_run()
    
    def test_log_training_history(self):
        """Test logging training history."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        logger.start_run()
        
        history = {
            'train_loss': [0.5, 0.4, 0.3],
            'val_loss': [0.6, 0.5, 0.4],
            'train_acc': [0.7, 0.8, 0.85],
            'val_acc': [0.65, 0.75, 0.80]
        }
        
        history_file = os.path.join(self.temp_dir, 'history.json')
        
        try:
            logger.log_training_history(history, save_path=history_file)
            self.assertTrue(os.path.exists(history_file))
        except Exception as e:
            self.fail(f"log_training_history raised an exception: {e}")
        
        logger.end_run()
    
    def test_flatten_dict(self):
        """Test dictionary flattening."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        nested_dict = {
            'model': {
                'type': 'cnn',
                'params': {
                    'layers': 3,
                    'dropout': 0.2
                }
            },
            'training': {
                'epochs': 100
            }
        }
        
        flat_dict = logger._flatten_dict(nested_dict)
        
        self.assertIn('model.type', flat_dict)
        self.assertIn('model.params.layers', flat_dict)
        self.assertIn('model.params.dropout', flat_dict)
        self.assertIn('training.epochs', flat_dict)
        
        self.assertEqual(flat_dict['model.type'], 'cnn')
        self.assertEqual(flat_dict['model.params.layers'], 3)


class TestMLflowHelperFunctions(unittest.TestCase):
    """Test MLflow helper functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.tracking_uri = os.path.join(self.temp_dir, 'mlruns')
        os.makedirs(self.tracking_uri, exist_ok=True)
    
    def tearDown(self):
        """Clean up after tests."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_auto_log_training(self):
        """Test automatic training logging."""
        logger = MLflowLogger(
            experiment_name='test_experiment',
            tracking_uri=self.tracking_uri
        )
        
        model = SimpleModel()
        config = {
            'model': {
                'type': 'SimpleModel',
                'num_classes': 2,
                'dropout': 0.0
            },
            'training': {
                'epochs': 10,
                'batch_size': 32,
                'learning_rate': 0.001,
                'optimizer': 'adam',
                'loss_function': 'cross_entropy'
            }
        }
        
        try:
            auto_log_training(logger, config, model, run_name='test_auto_log')
            self.assertIsNotNone(logger.get_run_id())
        except Exception as e:
            self.fail(f"auto_log_training raised an exception: {e}")
        finally:
            logger.end_run()


class TestMLflowIntegration(unittest.TestCase):
    """Integration tests for MLflow logger."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.tracking_uri = os.path.join(self.temp_dir, 'mlruns')
        os.makedirs(self.tracking_uri, exist_ok=True)
    
    def tearDown(self):
        """Clean up after tests."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_full_training_workflow(self):
        """Test complete training workflow with MLflow."""
        logger = MLflowLogger(
            experiment_name='test_workflow',
            tracking_uri=self.tracking_uri
        )
        
        # Start run
        logger.start_run(run_name='full_workflow_test')
        
        # Log parameters
        logger.log_params({
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 5
        })
        
        # Simulate training epochs
        for epoch in range(5):
            metrics = {
                'train_loss': 0.5 - epoch * 0.1,
                'val_loss': 0.6 - epoch * 0.08,
                'train_acc': 0.7 + epoch * 0.05,
                'val_acc': 0.65 + epoch * 0.05
            }
            logger.log_metrics(metrics, step=epoch)
        
        # Log artifacts
        temp_file = os.path.join(self.temp_dir, 'results.txt')
        with open(temp_file, 'w') as f:
            f.write('training completed')
        logger.log_artifact(temp_file)
        
        # End run
        run_id = logger.get_run_id()
        logger.end_run()
        
        self.assertIsNotNone(run_id)


if __name__ == '__main__':
    unittest.main()
