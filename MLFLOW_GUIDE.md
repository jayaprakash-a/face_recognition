# MLflow Integration Guide

This guide explains how to use MLflow for experiment tracking in the Face Recognition Network project.

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Using MLflow Logger](#using-mlflow-logger)
- [Viewing Experiments](#viewing-experiments)
- [Advanced Usage](#advanced-usage)
- [Best Practices](#best-practices)

## Overview

MLflow is an open-source platform for managing the machine learning lifecycle, including experimentation, reproducibility, and deployment. This project integrates MLflow for:

- **Experiment Tracking**: Log parameters, metrics, and artifacts
- **Model Versioning**: Track different model versions and configurations
- **Visualization**: Interactive dashboard for comparing experiments
- **Artifact Management**: Store models, plots, and other files

## Installation

MLflow is included in `requirements.txt`:

```bash
pip install mlflow
```

Or install manually:

```bash
pip install mlflow==2.9.2
```

## Quick Start

### 1. Enable MLflow in Training

```python
from src.training.train import Trainer

# Create trainer with MLflow enabled
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    use_mlflow=True,  # Enable MLflow
    mlflow_experiment='face_recognition'  # Experiment name
)

# Train with MLflow logging
history = trainer.train(run_name='baseline_v1')
```

### 2. View Results in MLflow UI

Start the MLflow UI:

**Windows (PowerShell):**

```powershell
.\start_mlflow_ui.ps1
```

**Linux/Mac:**

```bash
bash start_mlflow_ui.sh
```

Or manually:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open your browser to: **http://127.0.0.1:5000**

## Using MLflow Logger

### Basic Usage

```python
from src.utils.mlflow_logger import MLflowLogger

# Initialize logger
logger = MLflowLogger(experiment_name='my_experiment')

# Start a run
logger.start_run(run_name='experiment_1')

# Log parameters
logger.log_params({
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100
})

# Log metrics
for epoch in range(100):
    logger.log_metrics({
        'train_loss': train_loss,
        'val_loss': val_loss,
        'train_acc': train_acc,
        'val_acc': val_acc
    }, step=epoch)

# Log artifacts
logger.log_artifact('models/best_model.pth', artifact_path='checkpoints')

# End run
logger.end_run()
```

### Logging Configuration

Log entire configuration files:

```python
# From dictionary
config = {
    'model': {'num_classes': 10, 'dropout': 0.2},
    'training': {'epochs': 100, 'lr': 0.001}
}
logger.log_config(config)

# From file
logger.log_config('configs/config.yaml')
```

### Logging Training History

```python
history = {
    'train_loss': [0.5, 0.4, 0.3],
    'val_loss': [0.6, 0.5, 0.4],
    'train_acc': [0.7, 0.8, 0.85],
    'val_acc': [0.65, 0.75, 0.80]
}

logger.log_training_history(history, save_path='history.json')
```

### Logging Models

```python
# Log PyTorch model
logger.log_model(
    model,
    artifact_path='model',
    registered_model_name='FaceRecognitionNet'
)
```

### Logging Visualizations

```python
import matplotlib.pyplot as plt

# Create a plot
fig, ax = plt.subplots()
ax.plot(history['train_loss'], label='Train Loss')
ax.plot(history['val_loss'], label='Val Loss')
ax.legend()

# Log the figure
logger.log_figure(fig, 'loss_curves.png')
```

### Setting Tags

```python
logger.set_tags({
    'framework': 'pytorch',
    'task': 'face_recognition',
    'version': 'v1.0',
    'developer': 'your_name'
})
```

## Viewing Experiments

### MLflow UI Features

1. **Experiments List**: View all experiments
2. **Runs Comparison**: Compare multiple runs side-by-side
3. **Metrics Visualization**: Plot metrics over time
4. **Artifact Browser**: Download models and files
5. **Search & Filter**: Find specific runs

### Comparing Runs

1. Select multiple runs (checkboxes)
2. Click "Compare" button
3. View parallel coordinates plot
4. Analyze metric differences

### Filtering Runs

Use the search bar with queries:

```
metrics.val_acc > 0.9
params.learning_rate = "0.001"
tags.version = "v1.0"
attributes.status = "FINISHED"
```

### Downloading Artifacts

1. Click on a run
2. Navigate to "Artifacts" tab
3. Click on file/folder to download

## Advanced Usage

### Nested Runs

```python
# Parent run
logger.start_run(run_name='hyperparameter_search')

for lr in [0.001, 0.01, 0.1]:
    # Nested child run
    logger.start_run(run_name=f'lr_{lr}', nested=True)
    logger.log_param('learning_rate', lr)
    # ... training ...
    logger.end_run()

# End parent run
logger.end_run()
```

### Auto-Logging

Use the convenience function for automatic setup:

```python
from src.utils.mlflow_logger import auto_log_training

auto_log_training(
    logger=logger,
    config=config,
    model=model,
    run_name='auto_experiment'
)
```

### Custom Tracking URI

Store experiments in a different location:

```python
logger = MLflowLogger(
    experiment_name='my_experiment',
    tracking_uri='/path/to/mlruns',
    artifact_location='/path/to/artifacts'
)
```

### Remote Tracking Server

Connect to a remote MLflow server:

```python
logger = MLflowLogger(
    experiment_name='my_experiment',
    tracking_uri='http://mlflow-server:5000'
)
```

## Best Practices

### 1. Naming Conventions

- **Experiments**: Use descriptive names (e.g., `face_recognition_v2`, `architecture_search`)
- **Runs**: Include key parameters (e.g., `resnet50_lr0.001_bs32`, `baseline_v1`)

### 2. What to Log

**Always log:**

- All hyperparameters
- Training/validation metrics per epoch
- Best model checkpoint
- Final model performance
- Training configuration file

**Consider logging:**

- Learning rate over time
- Gradient norms
- Model architecture diagram
- Sample predictions
- Confusion matrices
- Training/validation curves

### 3. Organization

```python
# Group related experiments
EXPERIMENT_GROUPS = {
    'baseline': 'face_recognition_baseline',
    'architecture': 'face_recognition_architecture_search',
    'hyperparameter': 'face_recognition_hyperparameter_tuning',
    'production': 'face_recognition_production'
}
```

### 4. Reproducibility

Always log:

```python
logger.log_params({
    'random_seed': 42,
    'pytorch_version': torch.__version__,
    'cuda_version': torch.version.cuda,
    'git_commit': get_git_commit()  # Custom function
})
```

### 5. Clean Up

```python
# At the end of training
logger.end_run()  # Always end runs properly
```

### 6. Error Handling

```python
try:
    logger.start_run()
    # ... training code ...
    logger.log_metrics(metrics)
except Exception as e:
    logger.set_tag('status', 'failed')
    logger.log_param('error', str(e))
    raise
finally:
    logger.end_run()
```

## Integration with Training Pipeline

The `Trainer` class automatically handles MLflow logging:

```python
from src.training.train import Trainer

# Configuration
config = {
    'model': {'num_classes': 10, 'dropout': 0.2},
    'training': {
        'epochs': 100,
        'batch_size': 32,
        'learning_rate': 0.001,
        'optimizer': 'adam',
        'loss_function': 'cross_entropy'
    }
}

# Create trainer with MLflow
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    use_mlflow=True,
    mlflow_experiment='face_recognition'
)

# Train (automatically logs everything)
history = trainer.train(run_name='experiment_1')
```

### What Gets Logged Automatically

- **Parameters**: All config values (flattened)
- **Metrics per epoch**:
  - `train_loss`
  - `train_acc`
  - `val_loss`
  - `val_acc`
  - `learning_rate`
- **Artifacts**:
  - Best model checkpoint
  - Training history JSON
- **Final metrics**:
  - `final_best_val_acc`
  - `total_training_time_minutes`
- **Tags**:
  - `device` (e.g., "cuda:0")
  - `framework` ("pytorch")
  - `task` ("face_recognition")

## Troubleshooting

### Issue: MLflow UI not starting

**Solution**: Check if port 5000 is available:

```bash
# Windows
netstat -ano | findstr :5000

# Linux/Mac
lsof -i :5000
```

Use a different port:

```bash
mlflow ui --port 5001
```

### Issue: Experiments not showing

**Solution**: Verify backend store location:

```bash
ls -la mlruns/
```

### Issue: Artifacts not saved

**Solution**: Check permissions and disk space:

```bash
df -h  # Check disk space
ls -la mlruns/  # Check permissions
```

## Examples

See complete examples in:

- `examples/train_with_mlflow.py` - Training with MLflow
- `examples/compare_experiments.py` - Experiment comparison
- `tests/test_mlflow_logger.py` - Unit tests with usage examples

## Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLflow Tracking API](https://mlflow.org/docs/latest/tracking.html)
- [MLflow PyTorch Integration](https://mlflow.org/docs/latest/python_api/mlflow.pytorch.html)

## Support

For issues or questions:

1. Check this guide
2. Review MLflow documentation
3. Check project issues on GitHub
4. Contact the development team
