# Face Recognition System

An automated face recognition system that processes family photos, detects faces, clusters them by identity, and trains a recognition model using state-of-the-art deep learning techniques.

## Features

- 🔍 **Automated Face Detection**: Uses MTCNN to detect faces in photos
- 🎯 **Smart Clustering**: Groups faces by identity using FaceNet embeddings and DBSCAN
- 🧠 **Deep Learning**: Trains a face recognition model using transfer learning
- 📊 **Comprehensive Evaluation**: Provides accuracy metrics, confusion matrix, and error analysis
- ⚙️ **Configurable**: Easy-to-use YAML configuration for all parameters

## Project Structure

```
face_recognition/
├── src/                      # Source code
│   ├── face_detection.py     # Face detection module
│   ├── face_clustering.py    # Face clustering module
│   ├── face_recognition.py   # Model training module
│   ├── evaluation.py         # Model evaluation module
│   └── utils.py              # Utility functions
├── config/
│   └── config.yaml           # Configuration file
├── data/
│   ├── raw/                  # Place your photos here
│   ├── detected_faces/       # Extracted face crops
│   ├── clustered/            # Faces organized by identity
│   └── models/               # Trained models and metadata
├── notebooks/                # Jupyter notebooks for exploration
├── main.py                   # Main pipeline orchestrator
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster processing)

### Setup

1. **Clone or navigate to the repository**:
   ```bash
   cd face_recognition
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   For GPU support, install PyTorch with CUDA:
   ```bash
   # Visit https://pytorch.org/get-started/locally/ for the right command
   # Example for CUDA 11.8:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

## Usage

### Quick Start

1. **Place your family photos** in the `data/raw/` directory

2. **Configure settings** (optional):
   Edit `config/config.yaml` to adjust parameters like detection threshold, clustering settings, etc.

3. **Run the full pipeline**:
   ```bash
   python main.py
   ```

   This will:
   - Detect faces in all photos
   - Cluster faces by identity
   - Train a recognition model
   - Evaluate the model

### Run Individual Steps

You can also run individual pipeline steps:

```bash
# Step 1: Face Detection
python main.py --step detect

# Step 2: Face Clustering
python main.py --step cluster

# Step 3: Model Training
python main.py --step train

# Step 4: Model Evaluation
python main.py --step evaluate
```

### Full Face & Eye Analysis

For a complete analysis of images including face detection, identity recognition, eyeglasses detection, and eye state (open/closed) in a single standalone script:

```bash
# Run full analysis on an image
python analyze_faces_complete.py --image path/to/photo.jpg --model-dir data/models --output results
```

This script will:
- Detect all faces using MTCNN
- Identify persons using the trained FaceNet model
- Detect if the person is wearing eyeglasses
- Analyze if eyes are open or closed
- Generate a visualization in the `--output` directory

**Requirements for `analyze_faces_complete.py`:**
- Pre-trained models in `data/models/`
- `best_model.pth` and `label_mapping.json` for face recognition
- `glasses_detector.pth` for eyeglasses detection
- `eye_state_detector/` directory for eye state classification

## Configuration

Edit `config/config.yaml` to customize:

- **Detection settings**: Confidence threshold, minimum face size
- **Clustering parameters**: DBSCAN epsilon, minimum samples
- **Training hyperparameters**: Learning rate, epochs, batch size
- **Data splits**: Train/validation/test ratios

## Output

After running the pipeline, you'll find:

### Clustered Faces (`data/clustered/`)
- Faces organized into folders by identity
- Folder names (e.g., `person_000`, `person_001`) serve as labels
- **You can rename these folders** to actual names for better organization

### Trained Model (`data/models/`)
- `best_model.pth`: Trained face recognition model
- `label_mapping.json`: Mapping between numeric labels and identity names
- `training_history.json`: Training metrics over epochs
- `evaluation_metrics.json`: Test set performance
- `confusion_matrix.png`: Visual confusion matrix
- `classification_report.txt`: Detailed per-class metrics

### Logs
- `face_recognition.log`: Detailed execution logs

## Model Architecture

- **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks)
- **Face Embeddings**: FaceNet (InceptionResnetV1 pretrained on VGGFace2)
- **Clustering**: DBSCAN (Density-Based Spatial Clustering)
- **Recognition**: Fine-tuned FaceNet with custom classification layer

## Tips for Best Results

1. **Photo Quality**: Use clear, well-lit photos for better detection
2. **Variety**: Include multiple photos per person from different angles
3. **Minimum Images**: Ensure at least 10-15 images per person for good training
4. **Manual Review**: After clustering, review the `data/clustered/` folders and:
   - Rename folders to actual names
   - Move misclassified faces to correct folders
   - Delete noise/unknown faces
5. **Re-train**: After manual corrections, re-run training:
   ```bash
   python main.py --step train
   python main.py --step evaluate
   ```

## Troubleshooting

### No faces detected
- Check if photos are in `data/raw/`
- Lower the `confidence_threshold` in config.yaml
- Ensure photos are in supported formats (jpg, png)

### Poor clustering results
- Adjust `eps` parameter in clustering config (try 0.3-0.7)
- Increase `min_samples` for stricter clusters
- Ensure sufficient variety in face angles

### Low training accuracy
- Increase number of images per person
- Review and correct clustering results manually
- Adjust learning rate or number of epochs
- Enable data augmentation in config

### Out of memory errors
- Reduce `batch_size` in config
- Use CPU instead of GPU (set `device: "cpu"`)
- Process fewer images at a time

## Advanced Usage

### Custom Configuration

Create a custom config file and use it:

```bash
python main.py --config my_config.yaml
```

### Using Trained Model for Inference

```python
import torch
from PIL import Image
from torchvision import transforms

# Load model
model = torch.load('data/models/best_model.pth')
model.eval()

# Load and preprocess image
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

image = Image.open('path/to/face.jpg')
image_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(image_tensor)
    predicted_label = output.argmax(1).item()

print(f"Predicted identity: {predicted_label}")
```

## License

This project is for personal/educational use.

## Acknowledgments

- [facenet-pytorch](https://github.com/timesler/facenet-pytorch) for pretrained models
- MTCNN and FaceNet papers for the underlying algorithms
