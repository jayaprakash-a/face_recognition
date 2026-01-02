"""
Model Profiling Module.

This module provides tools to profile deep learning models and compute
computational complexity metrics such as FLOPs and parameter counts.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Tuple, Optional
import json
from datetime import datetime

try:
    from ptflops import get_model_complexity_info
    PTFLOPS_AVAILABLE = True
except ImportError:
    PTFLOPS_AVAILABLE = False
    print("Warning: ptflops not installed. Install with: pip install ptflops")

from src.models.face_recognition_net import LightweightFaceNet, FaceRecognitionModel


class ModelProfiler:
    """
    Profile neural network models for computational complexity.
    
    Computes MACs (Multiply-Accumulate operations) and parameter counts.
    """
    
    def __init__(self, model: nn.Module, input_size: Tuple[int, int, int] = (3, 112, 112)):
        """
        Initialize model profiler.
        
        Args:
            model: PyTorch model to profile.
            input_size: Input tensor size (channels, height, width).
        """
        self.model = model
        self.input_size = input_size
        self.profile_results = None
    
    def count_parameters(self) -> Dict[str, int]:
        """
        Count model parameters.
        
        Returns:
            Dictionary with total, trainable, and non-trainable parameters.
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': non_trainable_params
        }
    
    def compute_macs(self) -> Dict[str, float]:
        """
        Compute MACs (Multiply-Accumulate operations) using ptflops.
        
        Returns:
            Dictionary with MACs in different units.
        """
        if not PTFLOPS_AVAILABLE:
            raise ImportError("ptflops is required for MACs computation. Install with: pip install ptflops")
        
        # Set model to eval mode
        self.model.eval()
        
        # Compute MACs and params
        macs, params = get_model_complexity_info(
            self.model,
            self.input_size,
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False
        )
        
        return {
            'macs': macs,
            'gmacs': macs / 1e9,
            'mmacs': macs / 1e6,
            'params_from_ptflops': params
        }
    
    def profile(self, detailed: bool = False) -> Dict:
        """
        Run complete profiling of the model.
        
        Args:
            detailed: If True, include layer-wise breakdown.
            
        Returns:
            Dictionary with profiling results.
        """
        # Count parameters
        param_counts = self.count_parameters()
        
        # Compute MACs
        try:
            mac_counts = self.compute_macs()
        except Exception as e:
            mac_counts = {'error': str(e)}
        
        # Get model info
        model_info = {
            'model_name': self.model.__class__.__name__,
            'input_size': self.input_size,
            'timestamp': datetime.now().isoformat()
        }
        
        # Combine results
        results = {
            'model_info': model_info,
            'parameters': param_counts,
            'computational_complexity': mac_counts
        }
        
        if detailed:
            results['layer_details'] = self._get_layer_details()
        
        self.profile_results = results
        return results
    
    def _get_layer_details(self) -> list:
        """Get details about each layer."""
        layer_details = []
        
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                num_params = sum(p.numel() for p in module.parameters())
                
                layer_info = {
                    'name': name,
                    'type': module.__class__.__name__,
                    'parameters': num_params
                }
                
                layer_details.append(layer_info)
        
        return layer_details
    
    def format_results(self, results: Optional[Dict] = None) -> str:
        """
        Format profiling results as a readable string.
        
        Args:
            results: Profiling results (uses last profile if None).
            
        Returns:
            Formatted string.
        """
        if results is None:
            results = self.profile_results
        
        if results is None:
            return "No profiling results available. Run profile() first."
        
        lines = []
        lines.append("=" * 70)
        lines.append("MODEL PROFILING REPORT")
        lines.append("=" * 70)
        
        # Model info
        model_info = results['model_info']
        lines.append(f"\nModel: {model_info['model_name']}")
        lines.append(f"Input Size: {model_info['input_size']}")
        lines.append(f"Timestamp: {model_info['timestamp']}")
        
        # Parameters
        params = results['parameters']
        lines.append(f"\nPARAMETERS:")
        lines.append(f"  Total:          {params['total']:,}")
        lines.append(f"  Trainable:      {params['trainable']:,}")
        lines.append(f"  Non-trainable:  {params['non_trainable']:,}")
        lines.append(f"  Size (MB):      {params['total'] * 4 / (1024**2):.2f}")
        
        # Computational complexity
        comp = results['computational_complexity']
        if 'error' not in comp:
            lines.append(f"\nCOMPUTATIONAL COMPLEXITY:")
            lines.append(f"  MACs:           {comp['macs']:,}")
            lines.append(f"  GMACs:          {comp['gmacs']:.4f}")
            lines.append(f"  MMACs:          {comp['mmacs']:.2f}")
        else:
            lines.append(f"\nCOMPUTATIONAL COMPLEXITY:")
            lines.append(f"  Error: {comp['error']}")
        
        # Layer details
        if 'layer_details' in results:
            lines.append(f"\nLAYER BREAKDOWN:")
            lines.append(f"  Total layers: {len(results['layer_details'])}")
        
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def save_report(self, output_path: str, format: str = 'txt'):
        """
        Save profiling report to file.
        
        Args:
            output_path: Path to save report.
            format: Output format ('txt' or 'json').
        """
        if self.profile_results is None:
            raise ValueError("No profiling results available. Run profile() first.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'txt':
            report = self.format_results()
            with open(output_path, 'w') as f:
                f.write(report)
        elif format == 'json':
            with open(output_path, 'w') as f:
                json.dump(self.profile_results, f, indent=2)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        print(f"Report saved to: {output_path}")


def profile_face_recognition_model(
    num_classes: int = 10,
    embedding_dim: int = 128,
    dropout: float = 0.2,
    input_size: int = 112,
    output_dir: str = "logs",
    save_report: bool = True,
    verbose: bool = True
) -> Dict:
    """
    Profile the face recognition model.
    
    Args:
        num_classes: Number of identity classes.
        embedding_dim: Embedding dimension.
        dropout: Dropout rate.
        input_size: Input image size.
        output_dir: Directory to save reports.
        save_report: Whether to save report to file.
        verbose: Whether to print results.
        
    Returns:
        Profiling results dictionary.
    """
    # Create model
    model = LightweightFaceNet(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        dropout=dropout,
        input_size=input_size
    )
    
    # Create profiler
    profiler = ModelProfiler(model, input_size=(3, input_size, input_size))
    
    # Run profiling
    results = profiler.profile(detailed=True)
    
    # Print results
    if verbose:
        print(profiler.format_results())
    
    # Save report
    if save_report:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save both txt and json
        profiler.save_report(output_dir / "model_profile.txt", format='txt')
        profiler.save_report(output_dir / "model_profile.json", format='json')
    
    return results


def profile_from_config(config_path: str = "configs/config.yaml", verbose: bool = True) -> Dict:
    """
    Profile model using configuration file.
    
    Args:
        config_path: Path to configuration file.
        verbose: Whether to print results.
        
    Returns:
        Profiling results dictionary.
    """
    from src.utils.config_loader import Config
    
    config = Config(config_path)
    
    # Get model parameters from config
    num_classes = config.get("num_classes", 10)
    embedding_dim = config.get("model.embedding_dim", 128)
    dropout = config.get("model.dropout", 0.2)
    input_size = config.get("model.input_size", 112)
    output_dir = config.get("logging.log_dir", "logs")
    
    return profile_face_recognition_model(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        dropout=dropout,
        input_size=input_size,
        output_dir=output_dir,
        save_report=True,
        verbose=verbose
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Profile face recognition model")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes")
    parser.add_argument("--embedding-dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--input-size", type=int, default=112, help="Input size")
    parser.add_argument("--output-dir", type=str, default="logs", help="Output directory")
    parser.add_argument("--config", type=str, help="Config file (overrides other args)")
    parser.add_argument("--quiet", action="store_true", help="Suppress output")
    
    args = parser.parse_args()
    
    try:
        if args.config:
            results = profile_from_config(args.config, verbose=not args.quiet)
        else:
            results = profile_face_recognition_model(
                num_classes=args.num_classes,
                embedding_dim=args.embedding_dim,
                dropout=args.dropout,
                input_size=args.input_size,
                output_dir=args.output_dir,
                save_report=True,
                verbose=not args.quiet
            )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
