# Face Detection Models Comparison

This document compares different face detection models for use in the lightweight face recognition system.

## Evaluated Models

### 1. MTCNN (Multi-task Cascaded Convolutional Networks)
**Library**: `facenet-pytorch`

**Pros**:
- High accuracy
- Performs face detection AND alignment in one pass
- Returns facial landmarks
- Well-tested and widely used
- Relatively lightweight

**Cons**:
- Slower than single-stage detectors
- Multiple networks (P-Net, R-Net, O-Net)

**Performance**:
- Speed: ~30-50ms per image (CPU)
- Accuracy: Very high
- Min face size: 20x20 pixels

**Recommendation**: ✅ **SELECTED for initial implementation**
- Good balance of accuracy and speed
- Built-in alignment helps recognition
- Easy integration via facenet-pytorch

---

### 2. RetinaFace
**Library**: Custom PyTorch implementation

**Pros**:
- State-of-the-art accuracy
- Single-stage detector (faster)
- Returns landmarks + 3D info
- Good for occluded faces

**Cons**:
- Heavier model
- Requires more dependencies
- More complex integration

**Performance**:
- Speed: ~20-40ms per image (GPU)
- Accuracy: Excellent
- Min face size: Configurable

**Recommendation**: 🔄 **Alternative option for future**

---

### 3. Haar Cascades
**Library**: OpenCV

**Pros**:
- Ultra-lightweight
- Very fast (CPU)
- No deep learning required
- Minimal dependencies

**Cons**:
- Lower accuracy
- Poor with occlusions
- No face alignment
- No landmarks

**Performance**:
- Speed: ~5-10ms per image (CPU)
- Accuracy: Moderate
- Min face size: 20x20 pixels

**Recommendation**: ⚠️ **Fallback option only**

---

## Final Decision: MTCNN

**Rationale**:
1. Best balance of accuracy and computational cost
2. Returns facial landmarks for alignment
3. Easy integration via `facenet-pytorch`
4. Well-maintained library
5. Suitable for lightweight deployment

**Installation**:
```bash
pip install facenet-pytorch
```

**Usage**:
```python
from facenet_pytorch import MTCNN

detector = MTCNN(keep_all=True, device='cuda')
boxes, probs, landmarks = detector.detect(image, landmarks=True)
```
