#!/bin/bash
# Activate Conda Environment Script for Bash
# Usage: source activate_env.sh  (or . activate_env.sh)

set -e

ENV_NAME="face_recog"

echo "==============================================="
echo "Conda Environment Activation Script"
echo "==============================================="
echo ""

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "✗ Conda not found!"
    echo ""
    echo "Please install Anaconda or Miniconda:"
    echo "  https://www.anaconda.com/download"
    echo ""
    return 1 2>/dev/null || exit 1
fi

echo "✓ Conda found: $(conda --version)"

# Check if environment exists
if conda env list | grep -q "^$ENV_NAME "; then
    echo "✓ Environment '$ENV_NAME' found"
    echo ""
    echo "Activating environment..."
    
    # Activate the environment
    conda activate $ENV_NAME
    
    echo ""
    echo "==============================================="
    echo "✓ Environment activated: $ENV_NAME"
    echo "==============================================="
    echo ""
    echo "Python version: $(python --version)"
    echo ""
    echo "Next step: Run the setup script"
    echo "  ./setup_packages.sh"
    
else
    echo "✗ Environment '$ENV_NAME' not found"
    echo ""
    echo "Creating environment..."
    
    # Accept TOS for conda channels
    echo "Accepting Anaconda TOS for required channels..."
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2 2>/dev/null || true
    
    # Create environment
    echo "Creating conda environment with Python 3.10..."
    conda create -n $ENV_NAME python=3.10 -y
    
    if [ $? -eq 0 ]; then
        echo "✓ Environment created successfully"
        echo ""
        echo "Activating environment..."
        conda activate $ENV_NAME
        
        echo ""
        echo "==============================================="
        echo "✓ Environment activated: $ENV_NAME"
        echo "==============================================="
        echo ""
        echo "Python version: $(python --version)"
        echo ""
        echo "Next step: Run the setup script"
        echo "  ./setup_packages.sh"
    else
        echo "✗ Failed to create environment"
        return 1 2>/dev/null || exit 1
    fi
fi

echo ""
