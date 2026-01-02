"""
MLflow logging utilities for experiment tracking.

This module provides utilities for logging experiments, parameters, metrics,
and artifacts to MLflow for comprehensive experiment tracking and comparison.
"""

import os
import mlflow
import torch
import json
from typing import Dict, Any, Optional, Union
from pathlib import Path
import yaml


class MLflowLogger:
    """
    MLflow logger for experiment tracking.
    
    This class provides a convenient interface for logging experiments to MLflow,
    including hyperparameters, metrics, artifacts, and models.
    
    Example:
        >>> logger = MLflowLogger(experiment_name="face_recognition")
        >>> logger.start_run(run_name="baseline_v1")
        >>> logger.log_params({"learning_rate": 0.001, "batch_size": 32})
        >>> logger.log_metrics({"train_loss": 0.5, "val_acc": 0.85}, step=1)
        >>> logger.log_model(model, "best_model")
        >>> logger.end_run()
    """
    
    def __init__(
        self,
        experiment_name: str = "face_recognition",
        tracking_uri: Optional[str] = None,
        artifact_location: Optional[str] = None
    ):
        """
        Initialize MLflow logger.
        
        Args:
            experiment_name: Name of the MLflow experiment.
            tracking_uri: URI for MLflow tracking server (default: ./mlruns).
            artifact_location: Location to store artifacts.
        """
        self.experiment_name = experiment_name
        
        # Set tracking URI
        if tracking_uri is None:
            tracking_uri = os.path.join(os.getcwd(), "mlruns")
        mlflow.set_tracking_uri(f"file:///{tracking_uri}")
        
        # Create or get experiment
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(
                    experiment_name,
                    artifact_location=artifact_location
                )
                self.experiment_id = experiment_id
            else:
                self.experiment_id = experiment.experiment_id
        except Exception as e:
            print(f"Warning: Could not create/get experiment: {e}")
            self.experiment_id = None
        
        mlflow.set_experiment(experiment_name)
        self.active_run = None
    
    def start_run(
        self,
        run_name: Optional[str] = None,
        nested: bool = False,
        tags: Optional[Dict[str, str]] = None
    ) -> mlflow.ActiveRun:
        """
        Start a new MLflow run.
        
        Args:
            run_name: Name for this run.
            nested: Whether to start a nested run.
            tags: Dictionary of tags to add to the run.
        
        Returns:
            Active MLflow run object.
        """
        self.active_run = mlflow.start_run(
            run_name=run_name,
            nested=nested,
            tags=tags
        )
        return self.active_run
    
    def end_run(self) -> None:
        """End the current MLflow run."""
        if self.active_run is not None:
            mlflow.end_run()
            self.active_run = None
    
    def log_param(self, key: str, value: Any) -> None:
        """
        Log a single parameter.
        
        Args:
            key: Parameter name.
            value: Parameter value.
        """
        mlflow.log_param(key, value)
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log multiple parameters.
        
        Args:
            params: Dictionary of parameter name-value pairs.
        """
        mlflow.log_params(params)
    
    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """
        Log a single metric.
        
        Args:
            key: Metric name.
            value: Metric value.
            step: Step number (e.g., epoch number).
        """
        mlflow.log_metric(key, value, step=step)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log multiple metrics.
        
        Args:
            metrics: Dictionary of metric name-value pairs.
            step: Step number (e.g., epoch number).
        """
        mlflow.log_metrics(metrics, step=step)
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """
        Log a local file or directory as an artifact.
        
        Args:
            local_path: Path to local file or directory.
            artifact_path: Path within artifact store to save to.
        """
        mlflow.log_artifact(local_path, artifact_path=artifact_path)
    
    def log_artifacts(self, local_dir: str, artifact_path: Optional[str] = None) -> None:
        """
        Log all files in a directory as artifacts.
        
        Args:
            local_dir: Path to local directory.
            artifact_path: Path within artifact store to save to.
        """
        mlflow.log_artifacts(local_dir, artifact_path=artifact_path)
    
    def log_model(
        self,
        model: torch.nn.Module,
        artifact_path: str = "model",
        registered_model_name: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Log a PyTorch model.
        
        Args:
            model: PyTorch model to log.
            artifact_path: Path within artifact store.
            registered_model_name: Name to register model under.
            **kwargs: Additional arguments for mlflow.pytorch.log_model.
        """
        mlflow.pytorch.log_model(
            model,
            artifact_path=artifact_path,
            registered_model_name=registered_model_name,
            **kwargs
        )
    
    def log_dict(
        self,
        dictionary: Dict[str, Any],
        artifact_file: str
    ) -> None:
        """
        Log a dictionary as a JSON artifact.
        
        Args:
            dictionary: Dictionary to log.
            artifact_file: Filename for the artifact.
        """
        mlflow.log_dict(dictionary, artifact_file)
    
    def log_figure(
        self,
        figure,
        artifact_file: str
    ) -> None:
        """
        Log a matplotlib figure.
        
        Args:
            figure: Matplotlib figure object.
            artifact_file: Filename for the artifact.
        """
        mlflow.log_figure(figure, artifact_file)
    
    def log_config(self, config: Union[Dict, str]) -> None:
        """
        Log configuration as parameters and artifact.
        
        Args:
            config: Configuration dictionary or path to config file.
        """
        if isinstance(config, str):
            # Load from file
            with open(config, 'r') as f:
                if config.endswith('.yaml') or config.endswith('.yml'):
                    config_dict = yaml.safe_load(f)
                else:
                    config_dict = json.load(f)
            # Log config file as artifact
            self.log_artifact(config)
        else:
            config_dict = config
        
        # Log flattened config as parameters
        flat_config = self._flatten_dict(config_dict)
        self.log_params(flat_config)
    
    def log_training_history(
        self,
        history: Dict[str, list],
        save_path: Optional[str] = None
    ) -> None:
        """
        Log training history (losses, accuracies over epochs).
        
        Args:
            history: Dictionary with metric names as keys and lists as values.
            save_path: Optional path to save history JSON file.
        """
        # Log each metric for each epoch
        for metric_name, values in history.items():
            for epoch, value in enumerate(values):
                self.log_metric(metric_name, value, step=epoch)
        
        # Save and log history as artifact
        if save_path is None:
            save_path = "training_history.json"
        
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        self.log_artifact(save_path, artifact_path="history")
    
    def log_checkpoint(
        self,
        checkpoint_path: str,
        artifact_path: str = "checkpoints"
    ) -> None:
        """
        Log a model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
            artifact_path: Path within artifact store.
        """
        self.log_artifact(checkpoint_path, artifact_path=artifact_path)
    
    def set_tags(self, tags: Dict[str, str]) -> None:
        """
        Set tags for the current run.
        
        Args:
            tags: Dictionary of tag name-value pairs.
        """
        mlflow.set_tags(tags)
    
    def set_tag(self, key: str, value: str) -> None:
        """
        Set a single tag.
        
        Args:
            key: Tag name.
            value: Tag value.
        """
        mlflow.set_tag(key, value)
    
    def get_run_id(self) -> Optional[str]:
        """
        Get the current run ID.
        
        Returns:
            Run ID if a run is active, None otherwise.
        """
        if self.active_run is not None:
            return self.active_run.info.run_id
        return None
    
    def _flatten_dict(
        self,
        d: Dict[str, Any],
        parent_key: str = '',
        sep: str = '.'
    ) -> Dict[str, Any]:
        """
        Flatten a nested dictionary.
        
        Args:
            d: Dictionary to flatten.
            parent_key: Parent key for recursion.
            sep: Separator for nested keys.
        
        Returns:
            Flattened dictionary.
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)


def log_model_summary(
    logger: MLflowLogger,
    model: torch.nn.Module,
    input_size: tuple,
    device: str = 'cpu'
) -> None:
    """
    Log model summary information.
    
    Args:
        logger: MLflow logger instance.
        model: PyTorch model.
        input_size: Input tensor size (without batch dimension).
        device: Device to use for model.
    """
    try:
        from torchinfo import summary
        
        # Get model summary
        model_summary = summary(
            model,
            input_size=(1, *input_size),
            device=device,
            verbose=0
        )
        
        # Log model parameters
        logger.log_params({
            'total_params': model_summary.total_params,
            'trainable_params': model_summary.trainable_params,
            'model_size_mb': model_summary.total_params * 4 / (1024 ** 2)  # Approximate
        })
        
        # Log summary as text artifact
        summary_text = str(model_summary)
        summary_file = "model_summary.txt"
        with open(summary_file, 'w') as f:
            f.write(summary_text)
        logger.log_artifact(summary_file, artifact_path="model")
        os.remove(summary_file)
        
    except ImportError:
        print("Warning: torchinfo not available, skipping model summary")


def auto_log_training(
    logger: MLflowLogger,
    config: Dict[str, Any],
    model: torch.nn.Module,
    run_name: Optional[str] = None
) -> None:
    """
    Automatically log training configuration and model information.
    
    Args:
        logger: MLflow logger instance.
        config: Training configuration dictionary.
        model: PyTorch model.
        run_name: Optional name for the run.
    """
    # Start run
    logger.start_run(run_name=run_name)
    
    # Log configuration
    logger.log_config(config)
    
    # Log model architecture
    if 'model' in config:
        logger.log_params({
            'model_type': config['model'].get('type', 'FaceRecognitionNet'),
            'num_classes': config['model'].get('num_classes', -1),
            'dropout': config['model'].get('dropout', -1)
        })
    
    # Log training hyperparameters
    if 'training' in config:
        training_params = config['training']
        logger.log_params({
            'epochs': training_params.get('epochs', -1),
            'batch_size': training_params.get('batch_size', -1),
            'learning_rate': training_params.get('learning_rate', -1),
            'optimizer': training_params.get('optimizer', 'unknown'),
            'loss_function': training_params.get('loss_function', 'unknown')
        })
    
    # Set tags
    logger.set_tags({
        'framework': 'pytorch',
        'task': 'face_recognition'
    })
    
    print(f"MLflow run started: {logger.get_run_id()}")
