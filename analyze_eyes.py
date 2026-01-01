"""
Eye and Glasses Analysis Script - DL Version (Cleaned Up)
Detect if a person is wearing eyeglasses and if their eyes are open using PyTorch models.
Includes visualization and efficient model management.
"""

import os
import argparse
import json
import logging
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from facenet_pytorch import MTCNN
from transformers import AutoImageProcessor, MobileNetV2ForImageClassification

def setup_logger(verbose: bool = False) -> logging.Logger:
    """Setup logging"""
    logger = logging.getLogger('EyeAnalysisDL')
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger

class EyeAnalyzerDL:
    """Cleaned up analyzer for eyeglasses and eye state"""
    
    def __init__(self, model_dir: str, logger: Optional[logging.Logger] = None):
        self.model_dir = model_dir
        self.logger = logger or setup_logger()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. Initialize Face/Landmark Detector
        self.detector = MTCNN(
            image_size=160,
            margin=0,
            min_face_size=20,
            device=self.device,
            post_process=False,
            select_largest=True
        )
        
        # 2. Load Glasses Model
        self.glasses_model = self._load_glasses_model(os.path.join(model_dir, "glasses_detector.pth"))
        
        # 3. Load Eye State Model & Processor
        self.eye_processor, self.eye_model = self._load_eye_state_model()
        
        # Transforms for Glasses (ImageNet compatible)
        self.glasses_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def _load_glasses_model(self, path: str) -> Optional[nn.Module]:
        if not os.path.exists(path):
            self.logger.warning(f"Glasses model weights not found at {path}")
            return None
        try:
            # Direct loading as per user preference (assumes whole model saved)
            model = torch.load(path, map_location=self.device)
            # Fix AvgPool2d compatibility if needed (common patch for some versions)
            for module in model.modules():
                if isinstance(module, nn.AvgPool2d):
                    module.divisor_override = None
            model.to(self.device).eval()
            self.logger.info(f"Glasses model loaded from {path}")
            return model
        except Exception as e:
            self.logger.error(f"Error loading glasses model: {e}")
            return None

    def _load_eye_state_model(self) -> Tuple[Optional[AutoImageProcessor], Optional[nn.Module]]:
        model_name = "MichalMlodawski/open-closed-eye-classification-mobilev2"
        # Try local first, then Hub
        local_path = os.path.join(self.model_dir, "eye_state_detector")
        load_path = local_path if os.path.exists(local_path) else model_name
        
        try:
            processor = AutoImageProcessor.from_pretrained(load_path)
            model = MobileNetV2ForImageClassification.from_pretrained(load_path)
            model.to(self.device).eval()
            self.logger.info(f"Eye state model loaded from {load_path}")
            return processor, model
        except Exception as e:
            self.logger.error(f"Error loading eye state model: {e}")
            return None, None

    def analyze(self, image_path: str) -> Dict[str, Any]:
        """Run full analysis on an image"""
        # Load Image
        image_pil = Image.open(image_path).convert("RGB")
        image_np = np.array(image_pil)
        
        results = {
            "image_path": image_path,
            "has_glasses": False,
            "glasses_label": "no-glasses",
            "eyes_open": True,
            "details": {}
        }

        # 1. Glasses Detection
        if self.glasses_model:
            input_tensor = self.glasses_transform(image_pil).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.glasses_model(input_tensor)
                _, pred = torch.max(out, 1)
            
            classes = ['glasses', 'no-glasses']
            results["glasses_label"] = classes[pred.item()]
            results["has_glasses"] = (pred.item() == 0) # Index 0 is 'glasses' based on user mapping
        
        # 2. Eye Landmarks and State
        boxes, probs, landmarks = self.detector.detect(image_pil, landmarks=True)
        
        if landmarks is not None and len(landmarks) > 0:
            landmark = landmarks[0]
            results["landmarks"] = landmark.tolist()
            
            # Sub-analysis for eyes
            if self.eye_model and self.eye_processor:
               
                def get_eye_state(pos):
                    
                    inputs = self.eye_processor(images=image_pil, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        outputs = self.eye_model(**inputs)
                        probs = torch.softmax(outputs.logits, dim=-1)
                        conf, pred = torch.max(probs, 1)
                    return (pred.item() == 1), conf.item()

                l_open, l_conf = get_eye_state(landmark[0]) # Left Eye
                r_open, r_conf = get_eye_state(landmark[1]) # Right Eye
                
                results["eyes_open"] = l_open or r_open
                results["details"].update({
                    "left_eye_open": bool(l_open),
                    "left_eye_conf": l_conf,
                    "right_eye_open": bool(r_open),
                    "right_eye_conf": r_conf
                })

        return results

    def visualize(self, image_path: str, results: Dict[str, Any], output_path: str):
        """Draw results and save"""
        img = cv2.imread(image_path)
        if img is None: return
        
        # Colors (BGR)
        GREEN = (0, 255, 0)
        RED = (0, 0, 255)
        YELLOW = (0, 255, 255)
        
        # 1. Overlay Glasses Status
        gl_text = f"Glasses: {results['glasses_label'].upper()}"
        cv2.putText(img, gl_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)
        
        # 2. Overlay Eye Status
        eye_text = f"Eyes: {'OPEN' if results['eyes_open'] else 'CLOSED'}"
        color = GREEN if results['eyes_open'] else RED
        cv2.putText(img, eye_text, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # 3. Draw Landmarks
        if "landmarks" in results:
            for i, (lx, ly) in enumerate(np.array(results["landmarks"])[:2]):
                cv2.circle(img, (int(lx), int(ly)), 5, color if i < 2 else (255, 255, 255), -1)

        cv2.imwrite(output_path, img)
        self.logger.info(f"Visualization saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Cleaned Eye & Glasses Analysis")
    parser.add_argument("--image", type=str, required=True, help="Path to input face crop")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory with models")
    parser.add_argument("--output", type=str, help="Output visualization path")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    
    args = parser.parse_args()
    analyzer = EyeAnalyzerDL(args.model_dir, setup_logger(args.verbose))
    
    results = analyzer.analyze(args.image)
    
    # Save/Show Text Results
    print(json.dumps(results, indent=2))
    
    # Save Visualization
    out_path = args.output or args.image.replace('.', '_analysed.')
    analyzer.visualize(args.image, results, out_path)

if __name__ == "__main__":
    main()
