#!/bin/bash
# Start MLflow UI
# This script launches the MLflow tracking UI for visualizing experiments

echo -e "\033[0;32mStarting MLflow UI...\033[0m"
echo ""

# Set backend store URI
BACKEND_STORE="./mlruns"

# Check if mlflow is installed
if ! command -v mlflow &> /dev/null; then
    echo -e "\033[0;31mERROR: MLflow is not installed or not in PATH\033[0m"
    echo -e "\033[0;33mPlease install MLflow: pip install mlflow\033[0m"
    exit 1
fi

MLFLOW_VERSION=$(mlflow --version 2>&1)
echo -e "\033[0;36mMLflow version: $MLFLOW_VERSION\033[0m"

# Create mlruns directory if it doesn't exist
if [ ! -d "$BACKEND_STORE" ]; then
    echo -e "\033[0;33mCreating mlruns directory...\033[0m"
    mkdir -p "$BACKEND_STORE"
fi

echo -e "\033[0;36mBackend store: $BACKEND_STORE\033[0m"
echo -e "\033[0;32mOpening MLflow UI at http://127.0.0.1:5000\033[0m"
echo ""
echo -e "\033[0;33mPress Ctrl+C to stop the server\033[0m"
echo ""

# Start MLflow UI
mlflow ui --backend-store-uri "$BACKEND_STORE" --host 127.0.0.1 --port 5000
