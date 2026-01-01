# Environment Setup Guide

## Anaconda/Conda Setup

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

### 3. Install PyTorch

**For GPU (CUDA 11.8):**
```powershell
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

**For CPU Only:**
```powershell
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
```

### 4. Install Remaining Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Verify Installation

```powershell
# Run dependency tests
pytest tests/test_dependencies.py -v

# Check PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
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
