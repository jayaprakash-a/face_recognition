# Feature Requirements: Lightweight Face Recognition Network

## 1. Project Overview
Development of a lightweight face recognition system using a top-down approach (Face Detection → Face Recognition). The system is designed to be efficient and robust, handling noisy samples and augmentations.

## 2. Technical Environment
- **Language**: Python 3.10
- **Framework**: PyTorch version > 2.0
- **Libraries**:
    - `ptflops`: For computing Multiply-Accumulate operations (MACs) and parameter counts.
    - `mlflow`: For experiment tracking, metric logging, and visualization.
    - `torchvision` (implied): For standard augmentations and datasets.

## 3. Core Functional Requirements

### 3.1. Architecture
- **Type**: Top-down pipeline.
- **Stage 1: Face Detection**: Detect faces within a given image.
- **Stage 2: Face Recognition**: Identify/Verify the detected face against a known database.
- **Regularization**: Implementation of Dropout layers with a probability of `0.2` in the network architecture to prevent overfitting.

### 3.2. Data Processing & Augmentation
- **Data Sources**:
    - Primary: User-provided sample dataset.
    - Noise Injection: Inclusion of noisy samples of "other" people to improve robustness.
- **Augmentations**:
    - Random Rotation.
    - Horizontal/Vertical Flipping.
    - (Optional) Brightness/Contrast adjustments.

### 3.3. Training & Evaluation
- **Metrics**:
    - Accuracy
    - Precision
    - Recall
- **Performance Profiling**:
    - Use `ptflops` to calculate and report the model's computational complexity (MACs) and size (number of parameters).
- **Logging**:
    - Integration with `mlflow` to log training run parameters, metrics (loss, accuracy, etc.) per epoch.
    - Visualization of loss function convergence graphs via `mlflow` UI.

## 4. Implementation Constraints
- **Lightweight Design**: The model must be optimized for low computational cost (verified via `ptflops`).

## 5. Future Roadmap (Out of Scope for Initial Release)
- **Advanced Loss Functions**: Exploration of ArcFace, CosFace, or Triplet Loss for improved discrimination in noisy conditions.
- **Bottom-up Approach**: Investigation of single-stage detectors that handle arbitrary numbers of faces and recognition simultaneously (e.g., RetinaFace logic adapted for embedding).
