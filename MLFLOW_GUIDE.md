# MLflow Integration Guide

## Overview

The face recognition system now includes **MLflow** for comprehensive experiment tracking. MLflow automatically logs:

- **Training**: Hyperparameters, metrics per epoch, model artifacts
- **Evaluation**: Test metrics, confusion matrix, classification reports
- **Inference**: Predictions and confidence scores

## Quick Start

### 1. View MLflow UI

After training or evaluation, launch the MLflow UI:

```bash
mlflow ui
```

Then open your browser to: `http://localhost:5000`

### 2. Training with MLflow

```bash
python main.py --step train
```

**What gets logged:**
- Hyperparameters (learning rate, batch size, epochs, etc.)
- Training loss and accuracy per epoch
- Validation loss and accuracy per epoch
- Best validation accuracy
- Model artifacts (best_model.pth)
- Label mapping
- Dataset statistics (train/val/test sizes)

### 3. Evaluation with MLflow

```bash
python main.py --step evaluate
```

**What gets logged:**
- Test accuracy, precision, recall, F1-score
- Confusion matrix (as artifact)
- Classification report (as artifact)
- Misclassified examples
- Sample predictions with confidence scores

### 4. Inference with MLflow

```bash
python inference.py --image path/to/face_image.jpg
```

**What gets logged:**
- Image path
- Predicted identity
- Confidence score
- Top-3 predictions with probabilities

## Configuration

Edit `config/config.yaml` to customize MLflow settings:

```yaml
mlflow:
  # Local directory or remote server URL
  tracking_uri: "mlruns"
  
  # Experiment name (groups related runs)
  experiment_name: "face_recognition"
  
  # Run names
  run_name: "training_run"
  eval_run_name: "evaluation_run"
```

### Remote Tracking Server

To use a remote MLflow server:

```yaml
mlflow:
  tracking_uri: "http://your-mlflow-server:5000"
  experiment_name: "face_recognition"
```

## MLflow UI Features

### 1. Compare Runs

- View all training runs side-by-side
- Compare hyperparameters and metrics
- Identify best performing configurations

### 2. Visualize Metrics

- Plot training/validation curves
- Track accuracy improvements over epochs
- Monitor loss convergence

### 3. View Artifacts

- Download trained models
- View confusion matrices
- Access classification reports
- Review misclassified examples

### 4. Search and Filter

- Filter runs by metrics (e.g., `metrics.val_accuracy > 90`)
- Search by parameters (e.g., `params.learning_rate = 0.001`)
- Sort by performance

## Advanced Usage

### Programmatic Access

```python
import mlflow

# Set tracking URI
mlflow.set_tracking_uri("mlruns")
mlflow.set_experiment("face_recognition")

# Start a run
with mlflow.start_run(run_name="custom_run"):
    # Log parameters
    mlflow.log_param("custom_param", value)
    
    # Log metrics
    mlflow.log_metric("custom_metric", value)
    
    # Log artifacts
    mlflow.log_artifact("path/to/file")
```

### Query Runs

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
experiment = client.get_experiment_by_name("face_recognition")

# Get all runs
runs = client.search_runs(experiment.experiment_id)

# Get best run by metric
best_run = client.search_runs(
    experiment.experiment_id,
    order_by=["metrics.val_accuracy DESC"],
    max_results=1
)[0]

print(f"Best run ID: {best_run.info.run_id}")
print(f"Best accuracy: {best_run.data.metrics['val_accuracy']}")
```

### Load Logged Model

```python
import mlflow.pytorch

# Load model from run
run_id = "your_run_id"
model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
```

## Metrics Tracked

### Training Metrics (per epoch)
- `train_loss`: Training loss
- `train_accuracy`: Training accuracy (%)
- `val_loss`: Validation loss
- `val_accuracy`: Validation accuracy (%)
- `best_val_accuracy`: Best validation accuracy achieved

### Evaluation Metrics
- `test_accuracy`: Test set accuracy (%)
- `test_precision`: Weighted precision (%)
- `test_recall`: Weighted recall (%)
- `test_f1_score`: Weighted F1-score (%)
- `num_test_samples`: Number of test samples

### Inference Metrics
- `confidence`: Prediction confidence score
- `top1_confidence`, `top2_confidence`, `top3_confidence`: Top-3 prediction scores

## Parameters Tracked

### Training Parameters
- `num_classes`: Number of identity classes
- `num_identities`: Number of unique identities
- `epochs`: Number of training epochs
- `batch_size`: Training batch size
- `learning_rate`: Learning rate
- `train_split`, `val_split`, `test_split`: Data split ratios
- `augmentation_enabled`: Whether data augmentation is used
- `device`: Training device (cuda/cpu)
- `total_images`: Total images in dataset
- `train_size`, `val_size`, `test_size`: Dataset split sizes

### Inference Parameters
- `image_path`: Path to input image
- `predicted_identity`: Predicted identity name
- `top1_identity`, `top2_identity`, `top3_identity`: Top-3 predictions

## Artifacts Logged

### Training Artifacts
- `best_model.pth`: Best model checkpoint
- `label_mapping.json`: Label to identity name mapping
- `training_history.json`: Training history (all epochs)

### Evaluation Artifacts
- `evaluation_metrics.json`: All evaluation metrics
- `classification_report.txt`: Detailed per-class metrics
- `confusion_matrix.png`: Confusion matrix visualization
- `misclassified_examples.json`: Misclassified samples

## Tips

1. **Experiment Naming**: Use descriptive experiment names for different model architectures or datasets
2. **Run Naming**: Use meaningful run names (e.g., "lr_0.001_batch_32") for easy identification
3. **Tagging**: Add tags to runs for better organization
4. **Notes**: Add notes to runs to document important observations
5. **Cleanup**: Periodically clean up old experiments to save disk space

## Troubleshooting

### MLflow UI not starting
```bash
# Check if port 5000 is in use
netstat -ano | findstr :5000

# Use different port
mlflow ui --port 5001
```

### Runs not appearing
- Check `tracking_uri` in config.yaml
- Ensure `mlruns` directory exists
- Verify experiment name matches

### Artifacts not logging
- Check file paths are correct
- Ensure files exist before logging
- Verify write permissions

## Example Workflow

```bash
# 1. Train model with MLflow tracking
python main.py --step train

# 2. Evaluate model with MLflow tracking
python main.py --step evaluate

# 3. View results in MLflow UI
mlflow ui

# 4. Run inference on new images
python inference.py --image data/detected_faces/face_001.jpg

# 5. Compare runs and select best model
# (Use MLflow UI to compare metrics)
```

## Next Steps

- Explore MLflow UI to visualize training progress
- Compare different hyperparameter configurations
- Track model performance over time
- Use MLflow Model Registry for production deployment
