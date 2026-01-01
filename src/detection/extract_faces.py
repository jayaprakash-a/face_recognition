"""
Batch face extraction script.

This module processes a dataset of images and extracts face regions,
saving them to a processed directory.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image
from tqdm import tqdm
import json

from src.detection.face_detector import FaceDetector, BoundingBox


class FaceExtractor:
    """
    Extract faces from a dataset of images.
    
    Processes images in a directory structure and saves cropped faces
    to an output directory.
    """
    
    def __init__(self,
                 detector: Optional[FaceDetector] = None,
                 target_size: Tuple[int, int] = (112, 112),
                 margin: float = 0.1,
                 save_metadata: bool = True):
        """
        Initialize face extractor.
        
        Args:
            detector: FaceDetector instance (created if None).
            target_size: Target size for cropped faces.
            margin: Margin to add around face (fraction).
            save_metadata: Whether to save detection metadata.
        """
        self.detector = detector if detector is not None else FaceDetector()
        self.target_size = target_size
        self.margin = margin
        self.save_metadata = save_metadata
    
    def extract_from_image(self, 
                          image_path: Path,
                          output_dir: Path,
                          prefix: str = "") -> Dict[str, any]:
        """
        Extract faces from a single image.
        
        Args:
            image_path: Path to input image.
            output_dir: Directory to save extracted faces.
            prefix: Prefix for output filenames.
            
        Returns:
            Dictionary with extraction results.
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Detect faces
            bboxes = self.detector.detect_faces(image)
            
            # Extract and save each face
            saved_faces = []
            
            for i, bbox in enumerate(bboxes):
                # Crop face
                face = self.detector.crop_face(
                    image, 
                    bbox, 
                    margin=self.margin,
                    target_size=self.target_size
                )
                
                # Generate output filename
                base_name = image_path.stem
                if prefix:
                    output_name = f"{prefix}_{base_name}_face{i}.jpg"
                else:
                    output_name = f"{base_name}_face{i}.jpg"
                
                output_path = output_dir / output_name
                
                # Save face
                face.save(output_path, quality=95)
                
                saved_faces.append({
                    'filename': output_name,
                    'bbox': bbox.to_dict(),
                    'index': i
                })
            
            return {
                'source': str(image_path),
                'num_faces': len(bboxes),
                'faces': saved_faces,
                'status': 'success'
            }
            
        except Exception as e:
            return {
                'source': str(image_path),
                'num_faces': 0,
                'faces': [],
                'status': 'error',
                'error': str(e)
            }
    
    def extract_from_directory(self,
                              input_dir: Path,
                              output_dir: Path,
                              class_name: Optional[str] = None,
                              verbose: bool = True) -> Dict[str, any]:
        """
        Extract faces from all images in a directory.
        
        Args:
            input_dir: Input directory with images.
            output_dir: Output directory for faces.
            class_name: Optional class name for file prefixes.
            verbose: Whether to show progress.
            
        Returns:
            Dictionary with extraction statistics.
        """
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        image_files = [
            f for f in input_dir.iterdir()
            if f.suffix.lower() in image_extensions and f.is_file()
        ]
        
        # Process images
        results = []
        
        iterator = tqdm(image_files, desc=f"Processing {input_dir.name}") if verbose else image_files
        
        for img_path in iterator:
            result = self.extract_from_image(
                img_path, 
                output_dir, 
                prefix=class_name or ""
            )
            results.append(result)
        
        # Compute statistics
        total_images = len(results)
        successful = sum(1 for r in results if r['status'] == 'success')
        failed = sum(1 for r in results if r['status'] == 'error')
        total_faces = sum(r['num_faces'] for r in results)
        no_face = sum(1 for r in results if r['num_faces'] == 0 and r['status'] == 'success')
        multiple_faces = sum(1 for r in results if r['num_faces'] > 1)
        
        stats = {
            'total_images': total_images,
            'successful': successful,
            'failed': failed,
            'total_faces_extracted': total_faces,
            'images_with_no_face': no_face,
            'images_with_multiple_faces': multiple_faces,
            'results': results
        }
        
        # Save metadata if requested
        if self.save_metadata:
            metadata_path = output_dir / 'extraction_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(stats, f, indent=2)
        
        return stats
    
    def extract_dataset(self,
                       input_root: Path,
                       output_root: Path,
                       verbose: bool = True) -> Dict[str, Dict[str, any]]:
        """
        Extract faces from entire dataset with class structure.
        
        Args:
            input_root: Root directory with class subdirectories.
            output_root: Root output directory.
            verbose: Whether to show progress.
            
        Returns:
            Dictionary mapping class names to extraction statistics.
        """
        if verbose:
            print(f"Extracting faces from {input_root}")
            print(f"Output directory: {output_root}")
            print("=" * 60)
        
        # Find all class directories
        class_dirs = [d for d in input_root.iterdir() if d.is_dir()]
        
        if len(class_dirs) == 0:
            raise ValueError(f"No class directories found in {input_root}")
        
        # Process each class
        all_stats = {}
        
        for class_dir in sorted(class_dirs):
            class_name = class_dir.name
            
            if verbose:
                print(f"\nProcessing class: {class_name}")
            
            # Create output directory for this class
            output_dir = output_root / class_name
            
            # Extract faces
            stats = self.extract_from_directory(
                input_dir=class_dir,
                output_dir=output_dir,
                class_name=class_name,
                verbose=verbose
            )
            
            all_stats[class_name] = stats
            
            if verbose:
                print(f"  Images processed: {stats['total_images']}")
                print(f"  Faces extracted: {stats['total_faces_extracted']}")
                print(f"  No face detected: {stats['images_with_no_face']}")
                print(f"  Multiple faces: {stats['images_with_multiple_faces']}")
        
        # Save overall statistics
        if self.save_metadata:
            summary_path = output_root / 'extraction_summary.json'
            
            summary = {
                'input_root': str(input_root),
                'output_root': str(output_root),
                'total_classes': len(all_stats),
                'per_class_stats': {
                    class_name: {
                        'total_images': stats['total_images'],
                        'total_faces': stats['total_faces_extracted'],
                        'no_face': stats['images_with_no_face'],
                        'multiple': stats['images_with_multiple_faces']
                    }
                    for class_name, stats in all_stats.items()
                }
            }
            
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            
            if verbose:
                print(f"\n✅ Summary saved to {summary_path}")
        
        if verbose:
            print("\n" + "=" * 60)
            print("✅ Face extraction complete!")
        
        return all_stats


def extract_faces_from_config(config_path: str = "configs/config.yaml",
                              input_root: Optional[str] = None,
                              output_root: Optional[str] = None,
                              verbose: bool = True) -> Dict[str, Dict[str, any]]:
    """
    Extract faces using configuration file.
    
    Args:
        config_path: Path to configuration file.
        input_root: Override input root directory.
        output_root: Override output root directory.
        verbose: Whether to show progress.
        
    Returns:
        Extraction statistics.
    """
    from src.utils.config_loader import Config
    
    config = Config(config_path)
    
    # Get paths from config or use overrides
    input_path = Path(input_root) if input_root else Path(config.get("data.raw_data_path"))
    output_path = Path(output_root) if output_root else Path(config.get("data.processed_data_path"))
    
    # Create detector
    detector = FaceDetector(
        device=config.get("face_detection.device"),
        min_confidence=config.get("face_detection.min_confidence"),
        min_face_size=config.get("face_detection.min_face_size")
    )
    
    # Create extractor
    extractor = FaceExtractor(
        detector=detector,
        target_size=(config.get("model.input_size"), config.get("model.input_size")),
        margin=0.1,
        save_metadata=True
    )
    
    # Extract faces
    return extractor.extract_dataset(input_path, output_path, verbose=verbose)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract faces from dataset"
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Input directory (overrides config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory (overrides config)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output"
    )
    
    args = parser.parse_args()
    
    try:
        stats = extract_faces_from_config(
            config_path=args.config,
            input_root=args.input,
            output_root=args.output,
            verbose=not args.quiet
        )
        
        # Print summary
        if not args.quiet:
            total_images = sum(s['total_images'] for s in stats.values())
            total_faces = sum(s['total_faces_extracted'] for s in stats.values())
            
            print("\nFINAL SUMMARY:")
            print(f"  Total classes: {len(stats)}")
            print(f"  Total images: {total_images}")
            print(f"  Total faces extracted: {total_faces}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
