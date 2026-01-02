"""Tests for device management utilities."""

import pytest
import torch
from unittest.mock import patch

from src.utils.device import (
    get_device,
    get_device_name,
    get_device_info,
    move_to_device,
    is_gpu_available,
    default_device
)


class TestGetDevice:
    """Test get_device function."""
    
    def test_auto_detect_returns_device(self):
        """Test that auto-detect returns a valid device."""
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type in ['cpu', 'cuda']
    
    def test_cpu_device(self):
        """Test explicit CPU device selection."""
        device = get_device('cpu')
        assert device.type == 'cpu'
    
    def test_cpu_device_uppercase(self):
        """Test CPU with uppercase."""
        device = get_device('CPU')
        assert device.type == 'cpu'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device(self):
        """Test CUDA device selection when available."""
        device = get_device('cuda')
        assert device.type == 'cuda'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_alias(self):
        """Test 'gpu' as alias for 'cuda'."""
        device = get_device('gpu')
        assert device.type == 'cuda'
    
    @pytest.mark.skipif(torch.cuda.is_available(), reason="Test requires no CUDA")
    def test_cuda_not_available_raises_error(self):
        """Test that requesting CUDA when unavailable raises error."""
        with pytest.raises(RuntimeError, match="CUDA.*not available"):
            get_device('cuda')
    
    def test_torch_device_passthrough(self):
        """Test that torch.device objects are passed through."""
        original = torch.device('cpu')
        device = get_device(original)
        assert device == original
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_specific_gpu(self):
        """Test specific GPU selection."""
        device = get_device('cuda:0')
        assert device.type == 'cuda'
        assert device.index == 0
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_invalid_gpu_index_raises_error(self):
        """Test that invalid GPU index raises error."""
        num_gpus = torch.cuda.device_count()
        with pytest.raises(ValueError, match="GPU.*requested but only"):
            get_device(f'cuda:{num_gpus + 10}')
    
    def test_invalid_device_string_raises_error(self):
        """Test that invalid device string raises error."""
        with pytest.raises(ValueError, match="Invalid device"):
            get_device('invalid')
    
    def test_none_returns_best_available(self):
        """Test that None returns best available device."""
        device = get_device(None)
        expected_type = 'cuda' if torch.cuda.is_available() else 'cpu'
        assert device.type == expected_type


class TestGetDeviceName:
    """Test get_device_name function."""
    
    def test_cpu_device_name(self):
        """Test CPU device name."""
        name = get_device_name(torch.device('cpu'))
        assert name == "CPU"
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_name(self):
        """Test CUDA device name."""
        device = torch.device('cuda:0')
        name = get_device_name(device)
        assert isinstance(name, str)
        assert len(name) > 0
        assert name != "CPU"
    
    def test_none_uses_default_device(self):
        """Test that None uses default device."""
        name = get_device_name(None)
        assert isinstance(name, str)
        assert len(name) > 0


class TestGetDeviceInfo:
    """Test get_device_info function."""
    
    def test_returns_dict(self):
        """Test that get_device_info returns a dictionary."""
        info = get_device_info()
        assert isinstance(info, dict)
    
    def test_has_required_keys(self):
        """Test that info dict has required keys."""
        info = get_device_info()
        required_keys = ['cuda_available', 'device_count', 'current_device', 'devices']
        for key in required_keys:
            assert key in info
    
    def test_cuda_available_is_bool(self):
        """Test that cuda_available is boolean."""
        info = get_device_info()
        assert isinstance(info['cuda_available'], bool)
    
    def test_device_count_is_int(self):
        """Test that device_count is integer."""
        info = get_device_info()
        assert isinstance(info['device_count'], int)
        assert info['device_count'] >= 0
    
    def test_current_device_is_torch_device(self):
        """Test that current_device is torch.device."""
        info = get_device_info()
        assert isinstance(info['current_device'], torch.device)
    
    def test_devices_is_list(self):
        """Test that devices is a list."""
        info = get_device_info()
        assert isinstance(info['devices'], list)
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_info(self):
        """Test device info when CUDA is available."""
        info = get_device_info()
        assert info['cuda_available'] is True
        assert info['device_count'] > 0
        assert len(info['devices']) == info['device_count']
        
        # Check first device has required fields
        dev = info['devices'][0]
        assert 'id' in dev
        assert 'name' in dev
        assert 'capability' in dev
        assert 'memory_total_gb' in dev
    
    @pytest.mark.skipif(torch.cuda.is_available(), reason="Test requires no CUDA")
    def test_no_cuda_device_info(self):
        """Test device info when CUDA is not available."""
        info = get_device_info()
        assert info['cuda_available'] is False
        assert info['device_count'] == 0
        assert len(info['devices']) == 0


class TestMoveToDevice:
    """Test move_to_device function."""
    
    def test_move_tensor_to_cpu(self):
        """Test moving tensor to CPU."""
        tensor = torch.randn(3, 3)
        result = move_to_device(tensor, 'cpu')
        assert result.device.type == 'cpu'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_move_tensor_to_cuda(self):
        """Test moving tensor to CUDA."""
        tensor = torch.randn(3, 3)
        result = move_to_device(tensor, 'cuda')
        assert result.device.type == 'cuda'
    
    def test_move_model_to_cpu(self):
        """Test moving model to CPU."""
        model = torch.nn.Linear(10, 5)
        result = move_to_device(model, 'cpu')
        # Check that parameters are on CPU
        for param in result.parameters():
            assert param.device.type == 'cpu'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_move_model_to_cuda(self):
        """Test moving model to CUDA."""
        model = torch.nn.Linear(10, 5)
        result = move_to_device(model, 'cuda')
        # Check that parameters are on CUDA
        for param in result.parameters():
            assert param.device.type == 'cuda'
    
    def test_move_list_of_tensors(self):
        """Test moving list of tensors."""
        tensors = [torch.randn(2, 2), torch.randn(3, 3)]
        result = move_to_device(tensors, 'cpu')
        assert isinstance(result, list)
        assert len(result) == 2
        for t in result:
            assert t.device.type == 'cpu'
    
    def test_move_tuple_of_tensors(self):
        """Test moving tuple of tensors preserves type."""
        tensors = (torch.randn(2, 2), torch.randn(3, 3))
        result = move_to_device(tensors, 'cpu')
        assert isinstance(result, tuple)
        assert len(result) == 2
    
    def test_move_dict_of_tensors(self):
        """Test moving dictionary of tensors."""
        data = {
            'x': torch.randn(2, 2),
            'y': torch.randn(3, 3)
        }
        result = move_to_device(data, 'cpu')
        assert isinstance(result, dict)
        assert 'x' in result and 'y' in result
        for t in result.values():
            assert t.device.type == 'cpu'
    
    def test_move_none_device_auto_detect(self):
        """Test that None device auto-detects."""
        tensor = torch.randn(2, 2)
        result = move_to_device(tensor, None)
        expected_type = 'cuda' if torch.cuda.is_available() else 'cpu'
        assert result.device.type == expected_type
    
    def test_non_tensor_passthrough(self):
        """Test that non-tensor objects are passed through."""
        obj = "not a tensor"
        result = move_to_device(obj)
        assert result == obj


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_is_gpu_available(self):
        """Test is_gpu_available function."""
        result = is_gpu_available()
        assert isinstance(result, bool)
        assert result == torch.cuda.is_available()
    
    def test_default_device(self):
        """Test default_device function."""
        device = default_device()
        assert isinstance(device, torch.device)
        expected_type = 'cuda' if torch.cuda.is_available() else 'cpu'
        assert device.type == expected_type


class TestIntegration:
    """Integration tests for device utilities."""
    
    def test_model_workflow(self):
        """Test typical model workflow with device management."""
        # Create model
        model = torch.nn.Linear(10, 5)
        
        # Move to device (auto-detect)
        model = move_to_device(model)
        
        # Create data
        x = torch.randn(4, 10)
        
        # Move data to same device
        x = move_to_device(x, model.parameters().__next__().device)
        
        # Forward pass should work
        y = model(x)
        
        # Check output is on correct device
        assert y.device == x.device
    
    def test_batch_processing(self):
        """Test batch processing with device management."""
        # Simulate a batch
        batch = {
            'images': torch.randn(8, 3, 224, 224),
            'labels': torch.randint(0, 10, (8,))
        }
        
        # Move to device
        batch = move_to_device(batch)
        
        # Check all items moved
        for v in batch.values():
            assert isinstance(v, torch.Tensor)
            assert v.device.type in ['cpu', 'cuda']
