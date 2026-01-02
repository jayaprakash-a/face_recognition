# Setup Scripts

This directory contains automated setup scripts for both PowerShell (Windows) and Bash (Linux/Mac).

## Scripts Overview

### 1. Environment Activation Scripts

- **`activate_env.ps1`** (PowerShell/Windows)
- **`activate_env.sh`** (Bash/Linux/Mac)

These scripts check for and create the conda environment `face_recog` with Python 3.10.

### 2. Package Installation Scripts

- **`setup_packages.ps1`** (PowerShell/Windows)
- **`setup_packages.sh`** (Bash/Linux/Mac)

These scripts:

- Detect NVIDIA GPU availability
- Determine CUDA version
- Install appropriate PyTorch (CUDA-enabled or CPU-only)
- Install other dependencies from requirements.txt

## Quick Start

### Windows (PowerShell)

```powershell
# Step 1: Create/activate conda environment
.\activate_env.ps1

# Step 2: Activate the environment (if not already active)
conda activate face_recog

# Step 3: Install packages with GPU detection
.\setup_packages.ps1

# Optional: Force CPU-only installation
.\setup_packages.ps1 -CpuOnly

# Optional: Specify CUDA version
.\setup_packages.ps1 -CudaVersion 12.4
```

### Linux/Mac (Bash)

```bash
# Step 1: Make scripts executable
chmod +x activate_env.sh setup_packages.sh

# Step 2: Create/activate conda environment
source activate_env.sh

# Step 3: Install packages with GPU detection
./setup_packages.sh

# Optional: Force CPU-only installation
./setup_packages.sh --cpu-only

# Optional: Specify CUDA version
./setup_packages.sh --cuda-version 12.4
```

## Script Details

### activate_env.ps1 / activate_env.sh

**Purpose:** Create and activate the conda environment.

**What it does:**

1. Check if conda is installed
2. Check if `face_recog` environment exists
3. Create environment if needed (Python 3.10)
4. Accept Anaconda TOS for required channels
5. Display activation instructions

**Usage:**

- PowerShell: `.\activate_env.ps1`
- Bash: `source activate_env.sh` (note: use `source` or `.`)

### setup_packages.ps1 / setup_packages.sh

**Purpose:** Detect GPU and install appropriate packages.

**What it does:**

1. Check that conda environment is activated
2. Detect NVIDIA GPU using `nvidia-smi`
3. Detect CUDA version
4. Install PyTorch:
   - CUDA 12.4+ → PyTorch with CUDA 12.4
   - CUDA 12.1-12.3 → PyTorch with CUDA 12.1
   - CUDA 11.x → PyTorch with CUDA 11.8
   - No GPU → CPU-only PyTorch
5. Install other packages from requirements.txt (excluding PyTorch packages)
6. Verify installation

**Options:**

- `--cpu-only` / `-CpuOnly`: Force CPU-only installation (ignore GPU)
- `--cuda-version X.X` / `-CudaVersion X.X`: Force specific CUDA version

**Usage:**

- PowerShell: `.\setup_packages.ps1`
- Bash: `./setup_packages.sh`

## Examples

### Example 1: Fresh Setup on Windows

```powershell
# Clone repository
git clone <repo-url>
cd face_recog_network

# Run setup
.\activate_env.ps1
conda activate face_recog
.\setup_packages.ps1
```

### Example 2: Fresh Setup on Linux

```bash
# Clone repository
git clone <repo-url>
cd face_recog_network

# Make scripts executable
chmod +x *.sh

# Run setup
source activate_env.sh
./setup_packages.sh
```

### Example 3: CPU-Only Setup

```powershell
# Windows
.\activate_env.ps1
conda activate face_recog
.\setup_packages.ps1 -CpuOnly
```

```bash
# Linux
source activate_env.sh
./setup_packages.sh --cpu-only
```

### Example 4: Specific CUDA Version

```powershell
# Windows - Force CUDA 11.8
.\setup_packages.ps1 -CudaVersion 11.8
```

```bash
# Linux - Force CUDA 12.1
./setup_packages.sh --cuda-version 12.1
```

## Verification

After running the scripts, verify your installation:

```bash
# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# Check device info
python -c "from src.utils.device import print_device_info; print_device_info()"

# Run tests
pytest tests/test_dependencies.py tests/test_device.py -v
```

## Troubleshooting

### Issue: "conda: command not found"

**Solution:**

- Windows: Use "Anaconda PowerShell Prompt" instead of regular PowerShell
- Linux/Mac: Initialize conda: `conda init bash` (or `zsh`), then restart shell

### Issue: "Cannot activate environment in script"

**Solution:**

- PowerShell: Run `conda activate face_recog` manually after `activate_env.ps1`
- Bash: Use `source activate_env.sh` (not `./activate_env.sh`)

### Issue: GPU not detected but nvidia-smi works

**Solution:**

1. Check CUDA drivers: `nvidia-smi`
2. Reinstall with specific CUDA version:
   - Windows: `.\setup_packages.ps1 -CudaVersion 12.4`
   - Linux: `./setup_packages.sh --cuda-version 12.4`

### Issue: Permission denied on Linux/Mac

**Solution:**

```bash
chmod +x activate_env.sh setup_packages.sh
```

## What Gets Installed

### PyTorch Versions

| System                  | PyTorch Package                         |
| ----------------------- | --------------------------------------- |
| GPU with CUDA 12.4+     | `torch+cu124` from download.pytorch.org |
| GPU with CUDA 12.1-12.3 | `torch+cu121` from download.pytorch.org |
| GPU with CUDA 11.x      | `torch+cu118` from download.pytorch.org |
| CPU-only (no GPU)       | `torch` (CPU version) from PyPI         |
| CPU-only (forced)       | `torch` (CPU version) from PyPI         |

### Additional Packages

All packages from `requirements.txt` except:

- `torch` (installed separately with CUDA support)
- `torchvision` (installed separately with CUDA support)
- `torchaudio` (installed separately with CUDA support)

## Clean Reinstall

To completely remove and reinstall:

```bash
# Remove environment
conda deactivate
conda env remove -n face_recog

# Run setup again
# Windows:
.\activate_env.ps1
conda activate face_recog
.\setup_packages.ps1

# Linux/Mac:
source activate_env.sh
./setup_packages.sh
```

## Script Output Examples

### Successful GPU Setup

```
===============================================
Face Recognition Network - Package Setup
===============================================

✓ Conda environment active: face_recog

[1/4] Detecting GPU...
  ✓ NVIDIA GPU detected:
    - Quadro P400, 580.97
  ✓ CUDA Version: 13.0

[2/4] Determining PyTorch installation...
  → Installing PyTorch with CUDA 12.4 support
    Index URL: https://download.pytorch.org/whl/cu124

[3/4] Installing PyTorch...
  ✓ PyTorch installed successfully

[4/4] Installing other dependencies from requirements.txt...
  Installing: 15 packages
  ✓ Dependencies installed successfully

Verifying installation...
PyTorch version: 2.6.0+cu124
CUDA available: True
CUDA version: 12.4
Device count: 1
Device name: Quadro P400

===============================================
✓ Package installation completed!
===============================================

Your system is configured to use GPU acceleration.
```

### CPU-Only Setup

```
[1/4] Detecting GPU...
  ✗ No NVIDIA GPU detected
  → Will install CPU-only PyTorch

[2/4] Determining PyTorch installation...
  → Installing CPU-only PyTorch

...

PyTorch version: 2.6.0+cpu
CUDA available: False
Running on CPU

Your system is configured for CPU-only execution.
```
