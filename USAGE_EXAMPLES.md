# Pipeline Usage Examples

This document provides practical examples for using the Face Recognition Network pipeline.

## Quick Start

### 1. Train a Model

```bash
python main.py --mode train --config configs/config.yaml
```

### 2. Train with MLflow Tracking

```bash
python main.py --mode train --config configs/config.yaml --mlflow
```

### 3. Evaluate a Trained Model

```bash
python main.py --mode eval --config configs/config.yaml --checkpoint models/checkpoints/best_model.pth
```

### 4. Run Full Pipeline

```bash
python main.py --mode full --config configs/config.yaml
```

## Detailed Examples

### Data Preparation

Organize your raw dataset into train/val/test splits:

```bash
python main.py --mode prepare --config configs/config.yaml
```

**Expected directory structure before:**

```
data/raw/
├── person1/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── person2/
│   └── ...
└── ...
```

**After preparation:**

```
data/processed/
├── train/
│   ├── person1/
│   └── person2/
├── val/
│   ├── person1/
│   └── person2/
└── test/
    ├── person1/
    └── person2/
```

### Face Extraction

Extract faces from organized dataset:

```bash
python main.py --mode extract --config configs/config.yaml
```

This will:

1. Detect faces in all images
2. Crop and align faces
3. Resize to configured size
4. Save processed images

### Training Workflows

#### Basic Training

```bash
python main.py --mode train --config configs/config.yaml
```

#### Resume Training

```bash
python main.py --mode train --config configs/config.yaml --resume models/checkpoints/checkpoint_epoch_10.pth
```

#### Training with Custom Device

```bash
# Use specific GPU
python main.py --mode train --config configs/config.yaml --device cuda:0

# Force CPU
python main.py --mode train --config configs/config.yaml --device cpu
```

#### Training with MLflow

```bash
# Enable experiment tracking
python main.py --mode train --config configs/config.yaml --mlflow

# View results
./start_mlflow_ui.ps1  # Windows
# or
bash start_mlflow_ui.sh  # Linux/Mac

# Open http://127.0.0.1:5000 in browser
```

### Evaluation

#### Evaluate Best Model

```bash
python main.py --mode eval --config configs/config.yaml --checkpoint models/checkpoints/best_model.pth
```

**Output:**

- `logs/evaluation/metrics.json` - Metrics in JSON format
- `logs/evaluation/evaluation_report.txt` - Text report
- `logs/evaluation/confusion_matrix.png` - Confusion matrix plot
- `logs/evaluation/roc_curves.png` - ROC curves
- `logs/evaluation/precision_recall_curves.png` - PR curves

#### Evaluate Specific Checkpoint

```bash
python main.py --mode eval --config configs/config.yaml --checkpoint models/checkpoints/checkpoint_epoch_50.pth
```

### Model Profiling

Check model computational complexity:

```bash
python main.py --mode profile --config configs/config.yaml
```

**Output:**

```
Model Complexity:
  Parameters: 1.23M
  MACs: 0.45 GMACs
```

Saved to: `logs/model_profile.txt`

### Complete Pipeline

Run all steps in sequence:

```bash
python main.py --mode full --config configs/config.yaml
```

**Pipeline steps:**

1. Data preparation
2. Face extraction
3. Model training
4. Model evaluation
5. Model profiling

## Configuration Examples

### Minimal Configuration

`configs/minimal_config.yaml`:

```yaml
data:
  raw_dir: data/raw
  processed_dir: data/processed
  image_size: [112, 112]
  batch_size: 32

model:
  num_classes: 10
  dropout: 0.2

training:
  epochs: 50
  learning_rate: 0.001
  optimizer: adam
  loss_function: cross_entropy
```

### Advanced Configuration

`configs/advanced_config.yaml`:

```yaml
data:
  raw_dir: data/raw
  processed_dir: data/processed
  image_size: [112, 112]
  batch_size: 64
  num_workers: 4
  train_ratio: 0.7
  val_ratio: 0.15
  test_ratio: 0.15

model:
  num_classes: 100
  dropout: 0.3

training:
  epochs: 200
  batch_size: 64
  learning_rate: 0.001
  optimizer: adamw
  weight_decay: 0.0001

  loss_function: focal
  focal_alpha: 0.25
  focal_gamma: 2.0

  scheduler: cosine
  scheduler_t_max: 200
  scheduler_eta_min: 0.00001

  early_stopping_patience: 20
  save_best_only: false
  log_interval: 10

detection:
  detector: mtcnn
  min_confidence: 0.95
```

## Python API Examples

### Using as Library

```python
from src.utils.config_loader import load_config
from src.models.face_recognition_net import FaceRecognitionNet
from src.training.train import Trainer
from src.data.dataloader import get_dataloaders

# Load configuration
config = load_config('configs/config.yaml')

# Create model
model = FaceRecognitionNet(
    num_classes=config['model']['num_classes'],
    dropout=config['model']['dropout']
)

# Get data loaders
train_loader, val_loader, test_loader = get_dataloaders(config)

# Create trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    use_mlflow=True
)

# Train
history = trainer.train()
```

### Custom Training Loop

```python
import torch
from src.models.face_recognition_net import FaceRecognitionNet
from src.training.loss import get_loss_function
from src.training.optimizer import get_optimizer_and_scheduler

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FaceRecognitionNet(num_classes=10).to(device)
loss_fn = get_loss_function({'training': {'loss_function': 'cross_entropy'}})
optimizer, scheduler = get_optimizer_and_scheduler(model, config)

# Training loop
for epoch in range(num_epochs):
    model.train()

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Forward
        outputs = model(images)
        logits = outputs['logits'] if isinstance(outputs, dict) else outputs
        loss = loss_fn(logits, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if scheduler:
        scheduler.step()
```

### Evaluation Script

```python
from src.evaluation.evaluate import evaluate_from_config

# Evaluate model
metrics = evaluate_from_config(
    config_path='configs/config.yaml',
    checkpoint_path='models/checkpoints/best_model.pth',
    output_dir='logs/evaluation'
)

print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"F1 Score: {metrics['f1_score']:.4f}")
```

## Common Workflows

### Experiment Tracking Workflow

```bash
# Start MLflow UI
./start_mlflow_ui.ps1

# Run multiple experiments
python main.py --mode train --config configs/baseline.yaml --mlflow
python main.py --mode train --config configs/dropout_0.3.yaml --mlflow
python main.py --mode train --config configs/focal_loss.yaml --mlflow

# Compare in MLflow UI at http://127.0.0.1:5000
```

### Hyperparameter Tuning

```bash
# Test different learning rates
for lr in 0.001 0.0005 0.0001; do
    # Update config programmatically or use different config files
    python main.py --mode train --config configs/lr_${lr}.yaml --mlflow
done

# View results in MLflow UI
```

### Production Deployment

```bash
# 1. Train final model
python main.py --mode train --config configs/production.yaml --mlflow

# 2. Evaluate on test set
python main.py --mode eval --config configs/production.yaml --checkpoint models/checkpoints/best_model.pth

# 3. Profile model
python main.py --mode profile --config configs/production.yaml

# 4. Export model (if needed)
# Custom export script for ONNX, TorchScript, etc.
```

### Debugging Workflow

```bash
# 1. Use small dataset
python main.py --mode train --config configs/debug.yaml

# 2. Check data with single batch
# Modify config to set epochs=1, batch_size=2

# 3. Profile model
python main.py --mode profile --config configs/debug.yaml
```

## Tips & Best Practices

### 1. Start Small

Begin with a small subset of data and few epochs to verify everything works:

```yaml
training:
  epochs: 5
  batch_size: 16
```

### 2. Use MLflow for Experiments

Always enable MLflow for serious experiments:

```bash
python main.py --mode train --config configs/config.yaml --mlflow
```

### 3. Save Intermediate Checkpoints

Set `save_best_only: false` to keep all checkpoints:

```yaml
training:
  save_best_only: false
```

### 4. Monitor GPU Usage

```bash
# Check GPU availability
nvidia-smi

# Monitor during training
watch -n 1 nvidia-smi
```

### 5. Use Early Stopping

Prevent overfitting with patience:

```yaml
training:
  early_stopping_patience: 10
```

### 6. Resume Interrupted Training

```bash
python main.py --mode train --config configs/config.yaml --resume models/checkpoints/checkpoint_epoch_25.pth
```

## Troubleshooting

### Out of Memory (OOM)

Reduce batch size:

```yaml
data:
  batch_size: 16 # or smaller
```

### Slow Training

Increase num_workers:

```yaml
data:
  num_workers: 4
```

### Poor Performance

Try different:

- Learning rates
- Optimizers (adam, adamw, sgd)
- Loss functions (cross_entropy, focal)
- Dropout rates
- Batch sizes

## Additional Resources

- [Configuration Guide](SETUP.md)
- [MLflow Guide](MLFLOW_GUIDE.md)
- [Model Architecture](docs/architecture.md)
- [Training Guide](docs/training.md)

## Support

For issues or questions:

1. Check this guide
2. Review error messages
3. Check logs in `logs/` directory
4. Review MLflow experiments
5. Contact development team
