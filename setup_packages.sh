#!/bin/bash
# Package Installation Script for Bash
# Detects GPU and installs appropriate PyTorch version + requirements.txt
# Usage: ./setup_packages.sh [--cpu-only] [--cuda-version 12.4]

set -e

# Parse arguments
CPU_ONLY=false
CUDA_VERSION=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --cpu-only)
            CPU_ONLY=true
            shift
            ;;
        --cuda-version)
            CUDA_VERSION="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--cpu-only] [--cuda-version 12.4]"
            exit 1
            ;;
    esac
done

echo "==============================================="
echo "Face Recognition Network - Package Setup"
echo "==============================================="
echo ""

# Check if in conda environment
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "✗ No conda environment activated!"
    echo ""
    echo "Please activate the environment first:"
    echo "  conda activate face_recog"
    echo ""
    echo "Or run: source activate_env.sh"
    exit 1
fi

echo "✓ Conda environment active: $CONDA_DEFAULT_ENV"
echo ""

# Function to check GPU availability
check_nvidia_gpu() {
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=name,driver_version --format=csv,noheader &> /dev/null
        return $?
    fi
    return 1
}

# Function to get CUDA version
get_cuda_version() {
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi | grep -oP 'CUDA Version:\s*\K[\d.]+' | head -1
    fi
}

# Step 1: Detect GPU
echo "[1/4] Detecting GPU..."
HAS_GPU=false
CUDA_AVAILABLE=false
DETECTED_CUDA=""

if [ "$CPU_ONLY" = true ]; then
    echo "  ⚠ CPU-only mode forced by flag"
elif check_nvidia_gpu; then
    HAS_GPU=true
    CUDA_AVAILABLE=true
    echo "  ✓ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | while read line; do
        echo "    - $line"
    done
    DETECTED_CUDA=$(get_cuda_version)
    if [ -n "$DETECTED_CUDA" ]; then
        echo "  ✓ CUDA Version: $DETECTED_CUDA"
    fi
else
    echo "  ✗ No NVIDIA GPU detected"
    echo "  → Will install CPU-only PyTorch"
fi
echo ""

# Step 2: Determine PyTorch installation command
echo "[2/4] Determining PyTorch installation..."

PYTORCH_PACKAGES="torch torchvision torchaudio"
INDEX_URL=""

if [ "$CUDA_AVAILABLE" = true ]; then
    # Determine CUDA version to use
    if [ -n "$CUDA_VERSION" ]; then
        TARGET_CUDA="$CUDA_VERSION"
    elif [ -n "$DETECTED_CUDA" ]; then
        TARGET_CUDA="$DETECTED_CUDA"
    else
        TARGET_CUDA="12.4"
    fi
    
    # Map to PyTorch CUDA versions
    CUDA_MAJOR=$(echo $TARGET_CUDA | cut -d. -f1)
    CUDA_MINOR=$(echo $TARGET_CUDA | cut -d. -f1-2)
    
    if (( CUDA_MAJOR >= 13 )) || (( $(echo "$CUDA_MINOR >= 12.4" | bc -l) )); then
        PYTORCH_CUDA="cu124"
        CUDA_LABEL="12.4"
    elif (( $(echo "$CUDA_MINOR >= 12.1" | bc -l) )); then
        PYTORCH_CUDA="cu121"
        CUDA_LABEL="12.1"
    else
        PYTORCH_CUDA="cu118"
        CUDA_LABEL="11.8"
    fi
    
    INDEX_URL="https://download.pytorch.org/whl/$PYTORCH_CUDA"
    echo "  → Installing PyTorch with CUDA $CUDA_LABEL support"
    echo "    Index URL: $INDEX_URL"
else
    echo "  → Installing CPU-only PyTorch"
fi
echo ""

# Step 3: Install PyTorch
echo "[3/4] Installing PyTorch..."

if [ -n "$INDEX_URL" ]; then
    PIP_CMD="pip install $PYTORCH_PACKAGES --index-url $INDEX_URL"
else
    PIP_CMD="pip install $PYTORCH_PACKAGES"
fi

echo "  Command: $PIP_CMD"
eval $PIP_CMD

if [ $? -eq 0 ]; then
    echo "  ✓ PyTorch installed successfully"
else
    echo "  ✗ PyTorch installation failed!"
    exit 1
fi
echo ""

# Step 4: Install requirements.txt (excluding PyTorch packages)
echo "[4/4] Installing other dependencies from requirements.txt..."

if [ -f "requirements.txt" ]; then
    # Filter out PyTorch packages and comments
    FILTERED_REQS=$(grep -v '^\s*#' requirements.txt | \
                    grep -v '^\s*$' | \
                    grep -v '^torch' | \
                    grep -v '^torchvision' | \
                    grep -v '^torchaudio')
    
    if [ -n "$FILTERED_REQS" ]; then
        REQ_COUNT=$(echo "$FILTERED_REQS" | wc -l)
        echo "  Installing: $REQ_COUNT packages"
        
        echo "$FILTERED_REQS" | while read pkg; do
            echo "    - $pkg"
        done
        
        echo "$FILTERED_REQS" | xargs pip install
        
        if [ $? -eq 0 ]; then
            echo "  ✓ Dependencies installed successfully"
        else
            echo "  ⚠ Some dependencies failed to install"
        fi
    else
        echo "  ℹ No additional packages to install"
    fi
else
    echo "  ⚠ requirements.txt not found"
fi
echo ""

# Step 5: Verify installation
echo "Verifying installation..."

python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'Device count: {torch.cuda.device_count()}')
    print(f'Device name: {torch.cuda.get_device_name(0)}')
else:
    print('Running on CPU')
"

echo ""
echo "==============================================="
echo "✓ Package installation completed!"
echo "==============================================="
echo ""

if [ "$CUDA_AVAILABLE" = true ]; then
    echo "Your system is configured to use GPU acceleration."
else
    echo "Your system is configured for CPU-only execution."
fi

echo ""
echo "Next steps:"
echo "  1. Run tests: pytest tests/"
echo "  2. Check device: python -c 'from src.utils.device import print_device_info; print_device_info()'"
echo "  3. Start developing!"
echo ""
