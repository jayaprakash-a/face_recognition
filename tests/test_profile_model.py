"""
Unit tests for model profiling module.

Tests the ModelProfiler class and profiling utilities.
"""

import pytest
import torch
import json
from pathlib import Path

from src.models.profile_model import (
    ModelProfiler,
    profile_face_recognition_model,
    PTFLOPS_AVAILABLE
)
from src.models.face_recognition_net import LightweightFaceNet


class TestModelProfiler:
    """Test ModelProfiler class."""
    
    def test_profiler_init(self):
        """Test profiler initialization."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model, input_size=(3, 112, 112))
        
        assert profiler.model is model
        assert profiler.input_size == (3, 112, 112)
        assert profiler.profile_results is None
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = LightweightFaceNet(num_classes=10, embedding_dim=128)
        profiler = ModelProfiler(model)
        
        param_counts = profiler.count_parameters()
        
        assert 'total' in param_counts
        assert 'trainable' in param_counts
        assert 'non_trainable' in param_counts
        
        assert param_counts['total'] > 0
        assert param_counts['trainable'] > 0
        assert param_counts['total'] == param_counts['trainable'] + param_counts['non_trainable']
    
    def test_count_parameters_frozen(self):
        """Test parameter counting with frozen layers."""
        model = LightweightFaceNet(num_classes=10)
        
        # Freeze some parameters
        for param in model.conv1.parameters():
            param.requires_grad = False
        
        profiler = ModelProfiler(model)
        param_counts = profiler.count_parameters()
        
        assert param_counts['non_trainable'] > 0
        assert param_counts['trainable'] < param_counts['total']
    
    @pytest.mark.skipif(not PTFLOPS_AVAILABLE, reason="ptflops not installed")
    def test_compute_macs(self):
        """Test MACs computation."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model, input_size=(3, 112, 112))
        
        mac_counts = profiler.compute_macs()
        
        assert 'macs' in mac_counts
        assert 'gmacs' in mac_counts
        assert 'mmacs' in mac_counts
        
        assert mac_counts['macs'] > 0
        assert mac_counts['gmacs'] > 0
        assert mac_counts['mmacs'] > 0
        
        # Check unit conversions
        assert abs(mac_counts['gmacs'] - mac_counts['macs'] / 1e9) < 1e-6
        assert abs(mac_counts['mmacs'] - mac_counts['macs'] / 1e6) < 1e-3
    
    @pytest.mark.skipif(not PTFLOPS_AVAILABLE, reason="ptflops not installed")
    def test_compute_macs_different_input_sizes(self):
        """Test MACs computation with different input sizes."""
        model = LightweightFaceNet(num_classes=10)
        
        input_sizes = [(3, 64, 64), (3, 112, 112), (3, 224, 224)]
        mac_values = []
        
        for input_size in input_sizes:
            profiler = ModelProfiler(model, input_size=input_size)
            mac_counts = profiler.compute_macs()
            mac_values.append(mac_counts['macs'])
        
        # Larger inputs should have more MACs
        assert mac_values[0] < mac_values[1] < mac_values[2]
    
    def test_profile(self):
        """Test complete profiling."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        
        results = profiler.profile(detailed=False)
        
        assert 'model_info' in results
        assert 'parameters' in results
        assert 'computational_complexity' in results
        
        assert results['model_info']['model_name'] == 'LightweightFaceNet'
        assert results['model_info']['input_size'] == (3, 112, 112)
    
    def test_profile_detailed(self):
        """Test profiling with detailed layer information."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        
        results = profiler.profile(detailed=True)
        
        assert 'layer_details' in results
        assert len(results['layer_details']) > 0
        
        # Check layer detail structure
        layer = results['layer_details'][0]
        assert 'name' in layer
        assert 'type' in layer
        assert 'parameters' in layer
    
    def test_format_results(self):
        """Test results formatting."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        
        results = profiler.profile()
        formatted = profiler.format_results(results)
        
        assert isinstance(formatted, str)
        assert 'MODEL PROFILING REPORT' in formatted
        assert 'PARAMETERS' in formatted
        assert 'Total:' in formatted
    
    def test_format_results_no_profile(self):
        """Test formatting without profiling first."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        
        formatted = profiler.format_results()
        
        assert 'No profiling results available' in formatted
    
    def test_save_report_txt(self, tmp_path):
        """Test saving report as text."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        profiler.profile()
        
        output_path = tmp_path / "report.txt"
        profiler.save_report(str(output_path), format='txt')
        
        assert output_path.exists()
        
        content = output_path.read_text()
        assert 'MODEL PROFILING REPORT' in content
    
    def test_save_report_json(self, tmp_path):
        """Test saving report as JSON."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        profiler.profile()
        
        output_path = tmp_path / "report.json"
        profiler.save_report(str(output_path), format='json')
        
        assert output_path.exists()
        
        with open(output_path, 'r') as f:
            data = json.load(f)
        
        assert 'model_info' in data
        assert 'parameters' in data
    
    def test_save_report_invalid_format(self, tmp_path):
        """Test saving report with invalid format."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        profiler.profile()
        
        output_path = tmp_path / "report.xml"
        
        with pytest.raises(ValueError, match="Unknown format"):
            profiler.save_report(str(output_path), format='xml')
    
    def test_save_report_no_profile(self, tmp_path):
        """Test saving report without profiling first."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        
        output_path = tmp_path / "report.txt"
        
        with pytest.raises(ValueError, match="No profiling results"):
            profiler.save_report(str(output_path))
    
    def test_save_report_creates_directory(self, tmp_path):
        """Test that save_report creates output directory."""
        model = LightweightFaceNet(num_classes=10)
        profiler = ModelProfiler(model)
        profiler.profile()
        
        output_path = tmp_path / "subdir" / "report.txt"
        assert not output_path.parent.exists()
        
        profiler.save_report(str(output_path), format='txt')
        
        assert output_path.parent.exists()
        assert output_path.exists()


class TestProfileFaceRecognitionModel:
    """Test profile_face_recognition_model function."""
    
    def test_profile_function(self, tmp_path):
        """Test profiling function."""
        results = profile_face_recognition_model(
            num_classes=10,
            embedding_dim=128,
            dropout=0.2,
            input_size=112,
            output_dir=str(tmp_path),
            save_report=True,
            verbose=False
        )
        
        assert 'model_info' in results
        assert 'parameters' in results
        assert 'computational_complexity' in results
        
        # Check that reports were saved
        assert (tmp_path / "model_profile.txt").exists()
        assert (tmp_path / "model_profile.json").exists()
    
    def test_profile_function_no_save(self):
        """Test profiling function without saving."""
        results = profile_face_recognition_model(
            num_classes=5,
            embedding_dim=64,
            save_report=False,
            verbose=False
        )
        
        assert results is not None
        assert 'parameters' in results
    
    def test_profile_function_different_sizes(self):
        """Test profiling with different model sizes."""
        results_small = profile_face_recognition_model(
            num_classes=5,
            embedding_dim=64,
            save_report=False,
            verbose=False
        )
        
        results_large = profile_face_recognition_model(
            num_classes=20,
            embedding_dim=256,
            save_report=False,
            verbose=False
        )
        
        # Larger model should have more parameters
        assert (results_large['parameters']['total'] > 
                results_small['parameters']['total'])


class TestOutputFormats:
    """Test output formatting and content."""
    
    def test_txt_report_content(self, tmp_path):
        """Test content of text report."""
        results = profile_face_recognition_model(
            num_classes=10,
            output_dir=str(tmp_path),
            save_report=True,
            verbose=False
        )
        
        txt_file = tmp_path / "model_profile.txt"
        content = txt_file.read_text()
        
        # Check for key sections
        assert 'LightweightFaceNet' in content
        assert 'Total:' in content
        assert 'Trainable:' in content
        assert 'GMACs:' in content or 'Error:' in content  # In case ptflops not available
    
    def test_json_report_structure(self, tmp_path):
        """Test structure of JSON report."""
        results = profile_face_recognition_model(
            num_classes=10,
            output_dir=str(tmp_path),
            save_report=True,
            verbose=False
        )
        
        json_file = tmp_path / "model_profile.json"
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Check structure
        assert 'model_info' in data
        assert 'parameters' in data
        assert 'computational_complexity' in data
        
        # Check model info
        assert data['model_info']['model_name'] == 'LightweightFaceNet'
        assert 'timestamp' in data['model_info']
        
        # Check parameters
        params = data['parameters']
        assert params['total'] == params['trainable'] + params['non_trainable']


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
