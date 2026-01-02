# Environment Setup Guide

## Quick Start (Recommended)

The easiest way to set up your environment is using the automated setup script that detects your hardware and installs the appropriate dependencies.

### 1. Create Conda Environment

```powershell
# Accept Terms of Service for all required channels
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2

# Create environment with Python 3.10
conda create -n face_recog python=3.10 -y
```

### 2. Activate Environment

```powershell
conda activate face_recog
```

### 3. Run Automated Setup

```powershell
# Automatic setup (detects GPU and installs appropriate PyTorch)
python setup_environment.py

# Or preview what will be installed without making changes
python setup_environment.py --dry-run

# Force specific CUDA version
python setup_environment.py --cuda-version 12.4
```

The setup script will:

- ✓ Detect if you have an NVIDIA GPU
- ✓ Install PyTorch with CUDA support (if GPU available) or CPU-only version
- ✓ Install all other dependencies from requirements.txt
- ✓ Verify the installation
- ✓ Create a device_config.py file with your system capabilities

### 4. Verify Installation

```powershell
# Check installation
python -c "from src.utils.device import print_device_info; print_device_info()"

# Run tests
pytest tests/test_dependencies.py tests/test_device.py -v
```

## Manual Setup (Advanced)

### Anaconda/Conda Setup

#### 1. Create and Activate Environment

Follow steps 1-2 from Quick Start above.

#### 2. Install PyTorch Manually

**For GPU (CUDA 12.4):**

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**For GPU (CUDA 12.1):**

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For GPU (CUDA 11.8):**

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CPU Only:**

```powershell
pip install torch torchvision torchaudio
```

#### 3. Install Remaining Dependencies

```powershell
pip install -r requirements.txt
```

#### 4. Verify Installation

```powershell
# Run dependency tests
pytest tests/test_dependencies.py -v

# Check PyTorch and device
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Detailed device information
python -c "from src.utils.device import print_device_info; print_device_info()"
```

## Alternative: Using venv (without Anaconda)

If you have Python 3.10 installed directly:

```powershell
# Create virtual environment
python3.10 -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

## Troubleshooting

### Conda not recognized

Make sure you're using **Anaconda PowerShell Prompt** or initialize conda:

```powershell
conda init powershell
```

### CUDA not available

- Check if you have an NVIDIA GPU
- Install appropriate CUDA drivers
- Use CPU version if no GPU available

### Import errors

Make sure the environment is activated:

```powershell
conda activate face_recog
```

## Next Steps

After successful installation, proceed to:

1. Prepare your dataset (see README.md)
2. Configure training parameters (configs/config.yaml)
3. Run training (python main.py --mode train)
