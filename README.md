# Lightweight Face Recognition Network

A PyTorch-based lightweight face recognition system using a top-down approach (Face Detection → Face Recognition). The system is designed to be efficient, robust to noise, and deployable on resource-constrained devices.

## 🎯 Project Overview

This project implements a complete face recognition pipeline with:
- **Face Detection**: Automated face localization in images
- **Face Recognition**: Lightweight CNN for identity verification and classification
- **Experiment Tracking**: MLflow integration for comprehensive metric logging
- **Performance Profiling**: Computational cost analysis using ptflops

## ✨ Features

- ✅ Lightweight deep learning architecture optimized for efficiency
- ✅ Robust data augmentation (rotation, flipping, color jitter)
- ✅ Dropout regularization (0.2 probability) for improved generalization
- ✅ Comprehensive metrics: Accuracy, Precision, Recall, F1-Score
- ✅ MLflow experiment tracking with loss visualization
- ✅ Model profiling (MACs and parameter count)
- ✅ Support for noisy samples and real-world variations

## 🔧 Technical Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10 |
| Deep Learning | PyTorch ≥ 2.0 |
| Model Profiling | ptflops |
| Experiment Tracking | MLflow |
| Computer Vision | OpenCV, Pillow |
| Testing | pytest, pytest-cov |
| Visualization | Matplotlib, Seaborn |
| Data Processing | NumPy, scikit-learn |

## 📋 Requirements

- Python 3.10
- PyTorch > 2.0
- CUDA-capable GPU (optional, for faster training)

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd face_recog_network
```

### 2. Set Up Virtual Environment

```bash
# Create virtual environment
python3.10 -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare Dataset

Organize your dataset in the following structure:
```
data/raw/
├── person1/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
├── person2/
│   ├── image_001.jpg
│   └── ...
└── unknown/  # Noisy samples of other people
    ├── image_001.jpg
    └── ...
```

### 5. Configure Training

Edit `configs/config.yaml` to customize hyperparameters:
```yaml
batch_size: 32
learning_rate: 0.001
epochs: 50
dropout: 0.2
image_size: 112
```

### 6. Train the Model

```bash
python main.py --mode train --config configs/config.yaml
```

### 7. Evaluate the Model

```bash
python main.py --mode eval --config configs/config.yaml
```

### 8. Profile Model Complexity

```bash
python main.py --mode profile --config configs/config.yaml
```

## 📊 MLflow Experiment Tracking

Start the MLflow UI to visualize training metrics:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open your browser to `http://localhost:5000`

## 📁 Project Structure

```
face_recog_network/
├── configs/              # Configuration files
│   └── config.yaml
├── data/                 # Dataset directory (gitignored)
│   ├── raw/             # Original images
│   └── processed/       # Preprocessed face crops
├── logs/                 # Training logs and reports (gitignored)
├── models/               # Saved model checkpoints (gitignored)
├── notebooks/            # Jupyter notebooks for experimentation
├── src/                  # Source code
│   ├── data/            # Data loading and augmentation
│   ├── detection/       # Face detection module
│   ├── models/          # Model architecture and profiling
│   ├── training/        # Training loop and loss functions
│   ├── evaluation/      # Metrics and visualization
│   └── utils/           # Utility functions
├── tests/                # Unit and integration tests
├── main.py               # Main pipeline entry point
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## 🧪 Testing

Run the test suite with:

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_model.py
```

## 📈 Performance Metrics

The model is evaluated on:
- **Accuracy**: Overall classification correctness
- **Precision**: Ratio of true positives to predicted positives
- **Recall**: Ratio of true positives to actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed per-class performance

## 🔬 Model Architecture

- **Type**: Lightweight Convolutional Neural Network
- **Regularization**: Dropout (p=0.2) in FC layers
- **Output**: 128-dimensional embedding vector
- **Loss**: Cross-Entropy Loss (Softmax)

## 📝 Future Enhancements

Planned improvements (see `implementation_plan.md` for details):

1. **Advanced Loss Functions**: ArcFace, CosFace, Triplet Loss
2. **Bottom-Up Approach**: Single-stage detection + recognition
3. **Model Optimization**: Quantization, pruning, ONNX export
4. **Real-Time Inference**: Video stream processing and webcam integration

## 📄 Documentation

- [`requirements.md`](requirements.md) - Detailed feature requirements
- [`implementation_plan.md`](implementation_plan.md) - Development roadmap with task breakdown

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the excellent deep learning framework
- MLflow for experiment tracking capabilities
- The computer vision research community for foundational papers

---

**Status**: 🚧 In Development

For issues and questions, please open a GitHub issue.
