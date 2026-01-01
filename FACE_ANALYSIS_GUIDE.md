# Face Analysis Script - Usage Guide

## Overview

The `analyze_faces.py` script detects **all faces** in a single image and identifies each person using the trained face recognition model. It generates an annotated visualization showing bounding boxes, identities, and confidence scores.

## Features

✅ **Multi-Face Detection**: Detects all faces in an image using MTCNN  
✅ **Face Recognition**: Identifies each detected face  
✅ **Visual Annotations**: Color-coded bounding boxes with labels  
✅ **Confidence Scores**: Shows recognition confidence for each face  
✅ **JSON Export**: Optional structured output  
✅ **Configurable Output**: Flags to control visualization and JSON dumps  

## Quick Start

### Basic Usage

```bash
python analyze_faces.py --image path/to/family_photo.jpg
```

This will:
1. Detect all faces in the image
2. Identify each person
3. Save annotated image as `family_photo_analyzed.jpg`
4. Print summary to console

### With Custom Output Path

```bash
python analyze_faces.py --image photo.jpg --output results/annotated.jpg
```

### Save Results as JSON

```bash
python analyze_faces.py --image photo.jpg --save-json
```

Creates `photo_results.json` with structured data:
```json
{
  "image_path": "photo.jpg",
  "num_faces": 3,
  "faces": [
    {
      "face_id": 0,
      "bbox": [120, 80, 220, 180],
      "detection_confidence": 0.998,
      "identity": "person_003",
      "recognition_confidence": 0.952,
      "top3_predictions": [
        {"identity": "person_003", "confidence": 0.952},
        {"identity": "person_007", "confidence": 0.034},
        {"identity": "person_001", "confidence": 0.011}
      ]
    },
    ...
  ],
  "unique_identities": ["person_003", "person_007", "person_001"]
}
```

### Disable Visualization

```bash
python analyze_faces.py --image photo.jpg --no-visualization --save-json
```

## Command-Line Arguments

| Argument               | Description                    | Default                  |
| ---------------------- | ------------------------------ | ------------------------ |
| `--image`              | Path to input image (required) | -                        |
| `--config`             | Path to config file            | `config/config.yaml`     |
| `--output`             | Path to save annotated image   | `<input>_analyzed.<ext>` |
| `--save-json`          | Save results as JSON           | `False`                  |
| `--save-visualization` | Save visualization image       | `True`                   |
| `--no-visualization`   | Disable visualization output   | `False`                  |

## Output Format

### Console Output

```
==============================================================
FACE ANALYSIS
==============================================================
INFO - Analyzing image: family_photo.jpg
INFO - Detected 3 faces
INFO -   Face 0: person_003 (confidence: 95.23%)
INFO -   Face 1: person_007 (confidence: 89.45%)
INFO -   Face 2: person_001 (confidence: 92.11%)
==============================================================
ANALYSIS SUMMARY
==============================================================
Image: family_photo.jpg
Faces detected: 3
Unique identities: 3
Identities found: person_003, person_007, person_001

Face Details:
  Face #0: person_003 (confidence: 95.23%)
  Face #1: person_007 (confidence: 89.45%)
  Face #2: person_001 (confidence: 92.11%)
==============================================================

✅ Analysis complete! Visualization saved to: family_photo_analyzed.jpg
📋 Identities: person_003, person_007, person_001
```

### Visualization Features

The annotated image includes:

1. **Bounding Boxes**: Color-coded for each unique identity
2. **Identity Labels**: Name and confidence percentage
3. **Face IDs**: Numbered circles for reference
4. **Title**: Summary of faces detected and identities found
5. **Color Consistency**: Same identity = same color across multiple faces

## How It Works

```mermaid
graph LR
    A[Input Image] --> B[Face Detection<br/>MTCNN]
    B --> C[Multiple Faces]
    C --> D[Crop Each Face]
    D --> E[Face Recognition<br/>FaceNet]
    E --> F[Identity + Confidence]
    F --> G[Annotated Image]
    F --> H[JSON Results]
```

### Pipeline Steps

1. **Load Image**: Read input image
2. **Detect Faces**: Use MTCNN to find all faces
3. **Apply NMS**: Remove duplicate detections
4. **Crop Faces**: Extract each face with padding
5. **Recognize**: Run recognition model on each face
6. **Aggregate**: Collect all results
7. **Visualize**: Create annotated image
8. **Export**: Save visualization and/or JSON

## Use Cases

### 1. Family Photo Analysis

```bash
python analyze_faces.py --image family_reunion.jpg --save-json
```

Identify everyone in a group photo.

### 2. Event Photography

```bash
python analyze_faces.py --image wedding_photo.jpg --output tagged/wedding.jpg
```

Tag attendees in event photos.

### 3. Batch Processing

```bash
for img in photos/*.jpg; do
    python analyze_faces.py --image "$img" --save-json
done
```

Process multiple images programmatically.

### 4. Data Export Only

```bash
python analyze_faces.py --image photo.jpg --no-visualization --save-json
```

Get structured data without visualization.

## Configuration

The script uses settings from `config/config.yaml`:

```yaml
detection:
  confidence_threshold: 0.9
  min_face_size: 40
  nms_iou_threshold: 0.5

paths:
  models: "data/models"
```

## Requirements

- Trained face recognition model (`data/models/best_model.pth`)
- Label mapping file (`data/models/label_mapping.json`)
- Input image with faces

## Tips

1. **Better Results**: Use clear, well-lit photos
2. **Multiple Faces**: Works best with 1-10 faces per image
3. **Face Size**: Faces should be at least 40x40 pixels
4. **Rename Identities**: Update `label_mapping.json` to use real names instead of `person_XXX`

## Troubleshooting

### No faces detected
- Check image quality and lighting
- Lower `confidence_threshold` in config
- Ensure faces are large enough (min 40px)

### Wrong identities
- Model needs more training data
- Check if person is in training set
- Review clustering results

### Model not found
- Train model first: `python main.py --step train`
- Check `data/models/best_model.pth` exists

## Example Output

Input: `family_photo.jpg`

Output visualization shows:
- 🟦 Blue box around "Dad" (95.2% confidence)
- 🟩 Green box around "Mom" (89.4% confidence)
- 🟥 Red box around "Sister" (92.1% confidence)

Each face has:
- Identity name
- Confidence percentage
- Numbered ID (#0, #1, #2)
- Color-coded border

## Integration

### Python Script

```python
from src.utils import load_config, setup_logging
from analyze_faces import FaceAnalyzer

config = load_config('config/config.yaml')
logger = setup_logging(config)

analyzer = FaceAnalyzer(config, logger)
results = analyzer.analyze_image('photo.jpg')

print(f"Found {results['num_faces']} faces")
for face in results['faces']:
    print(f"  {face['identity']}: {face['recognition_confidence']:.2%}")
```

### API Usage

```python
# Analyze image
results = analyzer.analyze_image('photo.jpg')

# Create visualization
viz_path = analyzer.visualize_results('photo.jpg', results, 'output.jpg')

# Access results
num_faces = results['num_faces']
identities = results['unique_identities']
face_details = results['faces']
```

## Advanced Usage

### Custom Visualization

Modify `visualize_results()` method to:
- Change colors
- Adjust font sizes
- Add custom annotations
- Modify layout

### Batch Processing Script

```python
import glob
from analyze_faces import FaceAnalyzer

analyzer = FaceAnalyzer(config, logger)

for image_path in glob.glob('photos/*.jpg'):
    results = analyzer.analyze_image(image_path)
    # Process results...
```

## Performance

- **Detection**: ~0.5-2 seconds per image (GPU)
- **Recognition**: ~0.1 seconds per face (GPU)
- **Visualization**: ~0.5 seconds
- **Total**: ~1-3 seconds for typical image with 3-5 faces

## Next Steps

1. Run on your photos: `python analyze_faces.py --image your_photo.jpg`
2. Review results and visualization
3. Update identity names in `label_mapping.json`
4. Process more images!
