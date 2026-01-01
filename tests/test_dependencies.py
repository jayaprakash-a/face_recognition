"""
Unit tests to verify all critical dependencies can be imported successfully.

This test module ensures that the development environment is properly configured
with all required libraries installed.
"""

import pytest
import sys


def test_pytorch_import():
    """Test that PyTorch can be imported and version is correct."""
    try:
        import torch
        assert hasattr(torch, '__version__')
        
        # Verify PyTorch version is 2.0 or higher
        version_parts = torch.__version__.split('.')
        major_version = int(version_parts[0])
        assert major_version >= 2, f"PyTorch version {torch.__version__} is less than 2.0"
        
    except ImportError as e:
        pytest.fail(f"Failed to import PyTorch: {e}")


def test_torchvision_import():
    """Test that torchvision can be imported."""
    try:
        import torchvision
        assert hasattr(torchvision, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import torchvision: {e}")


def test_cuda_availability():
    """Test CUDA availability (optional, warning only if not available)."""
    import torch
    
    if torch.cuda.is_available():
        print(f"\nCUDA is available! Device count: {torch.cuda.device_count()}")
        print(f"Current device: {torch.cuda.get_device_name(0)}")
    else:
        print("\nWarning: CUDA is not available. Training will use CPU.")


def test_ptflops_import():
    """Test that ptflops can be imported for model profiling."""
    try:
        import ptflops
        assert hasattr(ptflops, 'get_model_complexity_info')
    except ImportError as e:
        pytest.fail(f"Failed to import ptflops: {e}")


def test_mlflow_import():
    """Test that MLflow can be imported for experiment tracking."""
    try:
        import mlflow
        assert hasattr(mlflow, '__version__')
        assert hasattr(mlflow, 'start_run')
    except ImportError as e:
        pytest.fail(f"Failed to import mlflow: {e}")


def test_opencv_import():
    """Test that OpenCV can be imported."""
    try:
        import cv2
        assert hasattr(cv2, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import cv2 (opencv-python): {e}")


def test_pillow_import():
    """Test that Pillow can be imported."""
    try:
        from PIL import Image
        assert hasattr(Image, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import Pillow: {e}")


def test_numpy_import():
    """Test that NumPy can be imported."""
    try:
        import numpy as np
        assert hasattr(np, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import numpy: {e}")


def test_sklearn_import():
    """Test that scikit-learn can be imported."""
    try:
        import sklearn
        assert hasattr(sklearn, '__version__')
        
        # Test specific modules we'll use
        from sklearn import metrics
        assert hasattr(metrics, 'accuracy_score')
        assert hasattr(metrics, 'precision_score')
        assert hasattr(metrics, 'recall_score')
        assert hasattr(metrics, 'confusion_matrix')
        
    except ImportError as e:
        pytest.fail(f"Failed to import scikit-learn: {e}")


def test_matplotlib_import():
    """Test that matplotlib can be imported."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        assert hasattr(matplotlib, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import matplotlib: {e}")


def test_seaborn_import():
    """Test that seaborn can be imported."""
    try:
        import seaborn as sns
        assert hasattr(sns, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import seaborn: {e}")


def test_yaml_import():
    """Test that PyYAML can be imported."""
    try:
        import yaml
        assert hasattr(yaml, 'safe_load')
        assert hasattr(yaml, 'safe_dump')
    except ImportError as e:
        pytest.fail(f"Failed to import yaml (PyYAML): {e}")


def test_pytest_import():
    """Test that pytest is available."""
    try:
        import pytest
        assert hasattr(pytest, '__version__')
    except ImportError as e:
        pytest.fail(f"Failed to import pytest: {e}")


def test_tqdm_import():
    """Test that tqdm can be imported for progress bars."""
    try:
        from tqdm import tqdm
        assert callable(tqdm)
    except ImportError as e:
        pytest.fail(f"Failed to import tqdm: {e}")


def test_python_version():
    """Test that Python version is 3.10."""
    version_info = sys.version_info
    assert version_info.major == 3, f"Python major version is {version_info.major}, expected 3"
    assert version_info.minor == 10, f"Python minor version is {version_info.minor}, expected 10"
    print(f"\nPython version: {sys.version}")


def test_all_critical_imports():
    """Consolidated test to verify all critical imports work together."""
    import_statements = [
        "import torch",
        "import torchvision",
        "import numpy as np",
        "import cv2",
        "from PIL import Image",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "import sklearn",
        "import yaml",
        "import mlflow",
        "import ptflops",
        "from tqdm import tqdm",
    ]
    
    for stmt in import_statements:
        try:
            exec(stmt)
        except ImportError as e:
            pytest.fail(f"Failed to execute '{stmt}': {e}")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
