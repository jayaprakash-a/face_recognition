"""
Optimized Batch Face Analysis Script
Detect and recognize all faces in multiple images with batch processing.

Requirements:
- torch, torchvision, facenet-pytorch, numpy, Pillow, matplotlib, opencv-python, transformers

Usage:
    python analyze_faces_batch.py --images photo1.jpg photo2.jpg --model-dir models
    python analyze_faces_batch.py --dir path/to/images --model-dir models
"""
import warnings
import os
import argparse
import json
import logging
import time
from typing import Dict, Any, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from facenet_pytorch import MTCNN, InceptionResnetV1
from transformers import AutoImageProcessor, MobileNetV2ForImageClassification
import matplotlib.pyplot as plt
import matplotlib.patches as patches

warnings.filterwarnings("ignore", message="Protobuf gencode version.*")
torch.nn.Module.dump_patches = False
warnings.filterwarnings("ignore", category=torch.serialization.SourceChangeWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    'detection': {
        'confidence_threshold': 0.95,
        'min_face_size': 40,
        'image_size': 160,
        'nms_iou_threshold': 0.4,
        'min_recognition_confidence': 0.70,
        'padding': 0.2
    },
    'batch_size': 4
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def setup_logger(verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger('BatchFaceAnalysis')
    if not logger.handlers:
        logger.setLevel(logging.DEBUG if verbose else logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

def load_image_rgb(path: str) -> Optional[np.ndarray]:
    try:
        img = cv2.imread(path)
        if img is None: return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return None

def non_max_suppression(boxes: np.ndarray, probs: np.ndarray, iou_threshold: float = 0.5) -> List[int]:
    if len(boxes) == 0: return []
    indices = np.argsort(probs)[::-1]
    keep = []
    while len(indices) > 0:
        current = indices[0]
        keep.append(current)
        if len(indices) == 1: break
        curr_box = boxes[current]
        rem_boxes = boxes[indices[1:]]
        x1 = np.maximum(curr_box[0], rem_boxes[:, 0])
        y1 = np.maximum(curr_box[1], rem_boxes[:, 1])
        x2 = np.minimum(curr_box[2], rem_boxes[:, 2])
        y2 = np.minimum(curr_box[3], rem_boxes[:, 3])
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        curr_area = (curr_box[2] - curr_box[0]) * (curr_box[3] - curr_box[1])
        rem_areas = (rem_boxes[:, 2] - rem_boxes[:, 0]) * (rem_boxes[:, 3] - rem_boxes[:, 1])
        union = curr_area + rem_areas - intersection
        iou = intersection / union
        indices = indices[1:][iou < iou_threshold]
    return keep

# ============================================================================
# BATCH ANALYZERS
# ============================================================================

class BatchFaceAnalyzer:
    def __init__(self, model_dir: str, device: torch.device, config: Dict, logger: logging.Logger):
        self.model_dir = model_dir
        self.device = device
        self.config = config
        self.logger = logger
        
        det_cfg = config['detection']
        self.detector = MTCNN(
            image_size=det_cfg['image_size'],
            margin=0,
            min_face_size=det_cfg['min_face_size'],
            thresholds=[0.6, 0.7, det_cfg['confidence_threshold']],
            device=self.device,
            keep_all=True
        )
        
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.recognition_model = None
        self.label_to_name = None
        self._load_recognition_model()

    def _load_recognition_model(self):
        model_path = os.path.join(self.model_dir, "best_model.pth")
        map_path = os.path.join(self.model_dir, "label_mapping.json")
        if not os.path.exists(model_path) or not os.path.exists(map_path):
            self.logger.warning("Recognition model or mapping missing. Recognition disabled.")
            return
        
        with open(map_path, 'r') as f:
            self.label_to_name = {int(k): v for k, v in json.load(f).items()}
        
        self.recognition_model = InceptionResnetV1(pretrained='vggface2', classify=False)
        self.recognition_model.logits = nn.Linear(512, len(self.label_to_name))
        checkpoint = torch.load(model_path, map_location=self.device)
        self.recognition_model.load_state_dict(checkpoint['model_state_dict'])
        self.recognition_model.to(self.device).eval()
        self.logger.info(f"Loaded recognition model with {len(self.label_to_name)} classes.")

    def detect_batch(self, images: List[np.ndarray]) -> List[Tuple[List[np.ndarray], List[float]]]:
        results = []
        threshold = self.config['detection']['confidence_threshold']
        iou_thresh = self.config['detection']['nms_iou_threshold']
        
        # MTCNN batch detection requires equal dimensions. 
        # Since images in a folder often vary, we detect individually.
        # Speed is still gained by batching the recognition and eye models later.
        for img in images:
            pil_img = Image.fromarray(img)
            boxes, probs = self.detector.detect(pil_img)
            
            if boxes is None:
                results.append(([], []))
                continue
            
            valid = [i for i, p in enumerate(probs) if p >= threshold]
            if not valid:
                results.append(([], []))
                continue
                
            v_boxes, v_probs = boxes[valid], probs[valid]
            keep = non_max_suppression(v_boxes, v_probs, iou_thresh)
            results.append(([v_boxes[i] for i in keep], [v_probs[i] for i in keep]))
            
        return results

    def recognize_batch(self, face_crops: List[np.ndarray]) -> List[Dict]:
        if not face_crops or self.recognition_model is None:
            return [{'identity': 'Unknown', 'confidence': 0.0, 'top3': []}] * len(face_crops)
        
        tensors = torch.stack([self.transform(Image.fromarray(fc)) for fc in face_crops]).to(self.device)
        
        with torch.no_grad():
            embeddings = self.recognition_model(tensors)
            logits = self.recognition_model.logits(embeddings)
            probs = torch.softmax(logits, dim=1)
            confidences, indices = probs.max(1)
        
        min_conf = self.config['detection']['min_recognition_confidence']
        results = []
        for i in range(len(face_crops)):
            score = confidences[i].item()
            idx = indices[i].item()
            
            top_p, top_i = probs[i].topk(min(3, len(self.label_to_name)))
            top3 = [{'identity': self.label_to_name[ti.item()], 'confidence': tp.item()} for tp, ti in zip(top_p, top_i)]
            
            identity = self.label_to_name[idx] if score >= min_conf else 'Unknown'
            results.append({'identity': identity, 'confidence': score, 'top3': top3})
        return results

class BatchEyeAnalyzer:
    def __init__(self, model_dir: str, device: torch.device, logger: logging.Logger):
        self.device = device
        self.logger = logger
        self.model_dir = model_dir
        
        # Landmark detector for eyes
        self.detector = MTCNN(image_size=160, margin=0, min_face_size=20, device=self.device, post_process=False, select_largest=True)
        
        # Glasses Model
        self.glasses_model = self._load_model(os.path.join(model_dir, "glasses_detector.pth"))
        self.glasses_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Eye State Model
        model_name = "MichalMlodawski/open-closed-eye-classification-mobilev2"
        local_path = os.path.join(model_dir, "eye_state_detector")
        load_path = local_path if os.path.exists(local_path) else model_name
        try:
            self.eye_processor = AutoImageProcessor.from_pretrained(load_path, use_fast=True)
            self.eye_model = MobileNetV2ForImageClassification.from_pretrained(load_path).to(self.device).eval()
            self.logger.info("Eye state model loaded.")
        except Exception as e:
            self.logger.error(f"Eye state model load failed: {e}")
            self.eye_model = None

    def _load_model(self, path):
        if not os.path.exists(path): return None
        try:
            m = torch.load(path, map_location=self.device)
            for module in m.modules():
                if isinstance(module, nn.AvgPool2d): module.divisor_override = None
            return m.eval()
        except Exception: return None

    def analyze_batch(self, face_crops: List[np.ndarray]) -> List[Dict]:
        if not face_crops: return []
        results = [{"has_glasses": False, "eyes_open": True} for _ in face_crops]
        pil_crops = [Image.fromarray(fc) for fc in face_crops]
        
        # Glasses Batch
        if self.glasses_model:
            g_tensors = torch.stack([self.glasses_transform(pc) for pc in pil_crops]).to(self.device)
            with torch.no_grad():
                out = self.glasses_model(g_tensors)
                preds = out.max(1)[1]
            for i, p in enumerate(preds):
                results[i]["has_glasses"] = (p.item() == 0)
                results[i]["glasses_label"] = "glasses" if p.item() == 0 else "no-glasses"

        # Eye State Batch
        if self.eye_model:
            inputs = self.eye_processor(images=pil_crops, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.eye_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                confs, preds = probs.max(1)
            for i, p in enumerate(preds):
                results[i]["eyes_open"] = (p.item() == 1)
                results[i]["eye_confidence"] = confs[i].item()

        return results

# ============================================================================
# MAIN ANALYZER
# ============================================================================

class BatchAnalyzer:
    def __init__(self, model_dir: str, config: Dict = None, verbose: bool = False):
        self.config = config or DEFAULT_CONFIG
        self.logger = setup_logger(verbose)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.face_analyzer = BatchFaceAnalyzer(model_dir, self.device, self.config, self.logger)
        self.eye_analyzer = BatchEyeAnalyzer(model_dir, self.device, self.logger)

    def process_images(self, image_paths: List[str], output_dir: str):
        batch_size = self.config['batch_size']
        all_results = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            self.logger.info(f"Processing batch {i//batch_size + 1}: {len(batch_paths)} images")
            
            # 1. Parallel Load
            with ThreadPoolExecutor() as executor:
                images = list(executor.map(load_image_rgb, batch_paths))
            
            valid_batch = [(p, img) for p, img in zip(batch_paths, images) if img is not None]
            if not valid_batch: continue
            
            paths, imgs = zip(*valid_batch)
            
            # 2. Batch Detection
            detection_results = self.face_analyzer.detect_batch(list(imgs))
            
            # 3. Collect all face crops across the batch
            batch_face_data = [] # List of (img_idx, bbox, prob, crop)
            for img_idx, (boxes, probs) in enumerate(detection_results):
                img = imgs[img_idx]
                for bbox, prob in zip(boxes, probs):
                    crop = self._crop_face(img, bbox)
                    batch_face_data.append({
                        'img_idx': img_idx,
                        'bbox': bbox,
                        'det_prob': prob,
                        'crop': crop
                    })
            
            if batch_face_data:
                crops = [fd['crop'] for fd in batch_face_data]
                
                # 4. Batch Recognition
                rec_results = self.face_analyzer.recognize_batch(crops)
                
                # 5. Batch Eye Analysis
                eye_results = self.eye_analyzer.analyze_batch(crops)
                
                # Merge results back
                for fd, rec, eye in zip(batch_face_data, rec_results, eye_results):
                    fd.update(rec)
                    fd.update(eye)

            # 6. Reconstruct per-image results
            for img_idx, (path, img) in enumerate(zip(paths, imgs)):
                img_faces = [fd for fd in batch_face_data if fd['img_idx'] == img_idx]
                
                # Deduplicate and Clean
                final_faces = self._filter_faces(img_faces)
                
                res = {
                    'image_path': path,
                    'num_faces': len(final_faces),
                    'faces': final_faces,
                    'unique_identities': list(set(f['identity'] for f in final_faces if f['identity'] != 'Unknown')),
                    'image_shape': img.shape
                }
                all_results.append(res)
                self.logger.info(f"  {os.path.basename(path)}: Found {res['num_faces']} faces.")

        return all_results

    def _crop_face(self, image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        pad = self.config['detection']['padding']
        pw, ph = (x2-x1)*pad, (y2-y1)*pad
        cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        cx2, cy2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
        return image[cy1:cy2, cx1:cx2]

    def _filter_faces(self, faces: List[Dict]) -> List[Dict]:
        # Keep highest confidence for each identity
        best = {}
        unknowns = []
        for f in faces:
            if f['identity'] == 'Unknown':
                unknowns.append(f)
                continue
            if f['identity'] not in best or f['confidence'] > best[f['identity']]['confidence']:
                best[f['identity']] = f
        
        filtered = list(best.values()) + unknowns
        # Format for output
        final = []
        for i, f in enumerate(filtered):
            if f['identity'] == 'Unknown': continue # Per requirements of original script's final result
            final.append({
                'face_id': i,
                'bbox': f['bbox'].tolist(),
                'detection_confidence': float(f['det_prob']),
                'identity': f['identity'],
                'recognition_confidence': f['confidence'],
                'has_glasses': f['has_glasses'],
                'eyes_open': f['eyes_open'],
                'top3_predictions': f['top3']
            })
        return final

    def visualize_all(self, results: List[Dict], output_dir: str):
        if not os.path.exists(output_dir): os.makedirs(output_dir, exist_ok=True)
        for res in results:
            img = load_image_rgb(res['image_path'])
            if img is None: continue
            
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            colors = plt.cm.tab10(np.linspace(0, 1, 10))
            
            for f in res['faces']:
                x1, y1, x2, y2 = f['bbox']
                c = colors[f['face_id'] % 10]
                ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=c, linewidth=2))
                lbl = f"{f['identity']}\nG:{'Y' if f['has_glasses'] else 'N'} E:{'O' if f['eyes_open'] else 'C'}"
                ax.text(x1, y1-5, lbl, color='white', fontsize=8, weight='bold', bbox=dict(facecolor=c, alpha=0.7))
            
            ax.set_title(f"{os.path.basename(res['image_path'])} - {res['num_faces']} faces")
            ax.axis('off')
            out_fn = os.path.join(output_dir, os.path.basename(res['image_path']).replace('.', '_batch.'))
            plt.savefig(out_fn, bbox_inches='tight', dpi=150)
            plt.close()

def main():
    parser = argparse.ArgumentParser(description="Optimized Batch Face Analysis")
    parser.add_argument('--image', type=str, nargs='+', help="One or more image files")
    parser.add_argument('--dir', type=str, help="Directory of images")
    parser.add_argument('--model-dir', type=str, default='models')
    parser.add_argument('--output', type=str, default='results_batch')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--verbose', action='store_true')
    
    args = parser.parse_args()
    
    image_paths = []
    if args.image: image_paths.extend(args.image)
    if args.dir:
        for f in os.listdir(args.dir):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(args.dir, f))
    
    if not image_paths:
        print("No images found to process.")
        return

    config = DEFAULT_CONFIG.copy()
    config['batch_size'] = args.batch_size
    
    start_time = time.time()
    analyzer = BatchAnalyzer(args.model_dir, config, args.verbose)
    results = analyzer.process_images(image_paths, args.output)
    
    with open(os.path.join(args.output, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
        
    analyzer.visualize_all(results, args.output)
    
    duration = time.time() - start_time
    print(f"\n✅ Processed {len(image_paths)} images in {duration:.2f}s ({duration/len(image_paths):.2f}s/img)")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
