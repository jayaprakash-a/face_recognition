# Standalone Face Analysis - Deployment Guide

## Overview

`analyze_faces.py` is now a **standalone script** that can be deployed independently without the full project structure. It has no dependencies on external config files or utility modules.

## What's Included

✅ **Embedded Configuration**: All settings built into the script  
✅ **Embedded Utilities**: No dependency on `src.utils`  
✅ **Minimal Requirements**: Only standard ML libraries needed  
✅ **Single File**: Easy to copy and deploy anywhere  

## Requirements

Only these Python packages are needed:

```bash
pip install torch torchvision facenet-pytorch numpy Pillow matplotlib opencv-python
```

## Deployment

### Option 1: Copy Single File

```bash
# Copy just the script and model files
cp analyze_faces.py /path/to/deployment/
cp -r data/models /path/to/deployment/models/
```

### Option 2: Minimal Package

```bash
# Create deployment package
mkdir face_analysis_deploy
cp analyze_faces.py face_analysis_deploy/
cp -r data/models face_analysis_deploy/models/
cd face_analysis_deploy
```

## Usage

### Basic Usage

```bash
python analyze_faces.py --image photo.jpg --model-dir models/
```

### With Custom Thresholds

```bash
python analyze_faces.py \
    --image photo.jpg \
    --model-dir models/ \
    --confidence-threshold 0.95 \
    --min-recognition-confidence 0.70
```

### Save Results as JSON

```bash
python analyze_faces.py \
    --image photo.jpg \
    --model-dir models/ \
    --save-json
```

### Disable Visualization

```bash
python analyze_faces.py \
    --image photo.jpg \
    --model-dir models/ \
    --no-visualization \
    --save-json
```

## Command-Line Arguments

| Argument                       | Required | Default                  | Description                     |
| ------------------------------ | -------- | ------------------------ | ------------------------------- |
| `--image`                      | Yes      | -                        | Path to input image             |
| `--model-dir`                  | No       | `data/models`            | Directory with model files      |
| `--output`                     | No       | `<input>_analyzed.<ext>` | Output visualization path       |
| `--save-json`                  | No       | `False`                  | Save results as JSON            |
| `--no-visualization`           | No       | `False`                  | Disable visualization           |
| `--confidence-threshold`       | No       | `0.95`                   | Detection confidence (0.0-1.0)  |
| `--min-recognition-confidence` | No       | `0.70`                   | Recognition threshold (0.0-1.0) |
| `--verbose`                    | No       | `False`                  | Enable verbose logging          |

## Required Files

The script needs these files in the model directory:

```
models/
├── best_model.pth          # Trained face recognition model
└── label_mapping.json      # Identity label mapping
```

## Configuration

All configuration is embedded in the script. To modify defaults, edit the `DEFAULT_CONFIG` dictionary:

```python
DEFAULT_CONFIG = {
    'detection': {
        'confidence_threshold': 0.95,
        'min_face_size': 40,
        'image_size': 160,
        'nms_iou_threshold': 0.4,
        'min_recognition_confidence': 0.70,
        'padding': 0.2
    }
}
```

## Features

### Automatic Filtering

1. **Detection Filtering**: Only faces with ≥95% detection confidence
2. **Recognition Filtering**: Only identities with ≥70% recognition confidence
3. **Duplicate Filtering**: One detection per person (highest confidence)
4. **Unknown Filtering**: Unknown faces excluded from results

### Output

**Console:**
```
INFO - Detected 3 faces
INFO -   Face 0: John (confidence: 85.23%)
INFO -   Face 1: Mary (confidence: 92.45%)
INFO -   Face 2: Bob (confidence: 78.91%)
INFO - Filtered 1 duplicate identity detections
INFO - Filtered out 2 Unknown faces from final results

✅ Analysis complete! Visualization saved to: photo_analyzed.jpg
📋 Identities: John, Mary, Bob
```

**JSON Output** (`--save-json`):
```json
{
  "image_path": "photo.jpg",
  "num_faces": 3,
  "faces": [
    {
      "face_id": 0,
      "bbox": [120, 80, 220, 180],
      "detection_confidence": 0.998,
      "identity": "John",
      "recognition_confidence": 0.852,
      "top3_predictions": [...]
    }
  ],
  "unique_identities": ["John", "Mary", "Bob"]
}
```

## Docker Deployment (Optional)

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
RUN pip install torch torchvision facenet-pytorch numpy Pillow matplotlib opencv-python-headless

# Copy script and models
COPY analyze_faces.py .
COPY models/ models/

ENTRYPOINT ["python", "analyze_faces.py"]
```

Build and run:

```bash
docker build -t face-analysis .
docker run -v $(pwd)/images:/images face-analysis --image /images/photo.jpg --model-dir models/
```

## API Integration

Use as a Python module:

```python
from analyze_faces import FaceAnalyzer, setup_logger

# Initialize
logger = setup_logger()
analyzer = FaceAnalyzer(model_dir='models/', logger=logger)

# Analyze image
results = analyzer.analyze_image('photo.jpg')

# Access results
print(f"Found {results['num_faces']} faces")
for face in results['faces']:
    print(f"{face['identity']}: {face['recognition_confidence']:.2%}")

# Create visualization
viz_path = analyzer.visualize_results('photo.jpg', results, 'output.jpg')
```

## Troubleshooting

### Model not found
```
ERROR - Model directory not found: models/
```
**Solution**: Ensure `best_model.pth` and `label_mapping.json` exist in the model directory.

### No faces detected
```
INFO - Detected 0 faces
```
**Solution**: Lower `--confidence-threshold` or check image quality.

### All faces marked as Unknown
```
INFO - Filtered out 5 Unknown faces from final results
```
**Solution**: Lower `--min-recognition-confidence` or retrain model with more data.

## Performance

- **Detection**: ~0.5-2 seconds per image (GPU)
- **Recognition**: ~0.1 seconds per face (GPU)
- **Total**: ~1-3 seconds for typical image with 3-5 faces

## Advantages of Standalone Version

✅ **Easy Deployment**: Single file + models  
✅ **No Config Files**: Everything embedded  
✅ **No Module Dependencies**: No `src.utils` or `src.face_detection`  
✅ **Portable**: Works anywhere with Python + dependencies  
✅ **Simple Integration**: Easy to use in other projects  
✅ **Docker-Ready**: Minimal container footprint  

## Next Steps

1. Copy `analyze_faces.py` to deployment location
2. Copy `data/models/` directory
3. Install Python dependencies
4. Run on your images!

```bash
python analyze_faces.py --image your_photo.jpg --model-dir models/
```
