#!/usr/bin/env pwsh
# Start MLflow UI
# This script launches the MLflow tracking UI for visualizing experiments

Write-Host "Starting MLflow UI..." -ForegroundColor Green
Write-Host ""

# Set backend store URI
$BACKEND_STORE = "./mlruns"

# Check if mlflow is installed
try {
    $mlflowVersion = mlflow --version 2>&1
    Write-Host "MLflow version: $mlflowVersion" -ForegroundColor Cyan
} catch {
    Write-Host "ERROR: MLflow is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install MLflow: pip install mlflow" -ForegroundColor Yellow
    exit 1
}

# Create mlruns directory if it doesn't exist
if (-not (Test-Path $BACKEND_STORE)) {
    Write-Host "Creating mlruns directory..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $BACKEND_STORE | Out-Null
}

Write-Host "Backend store: $BACKEND_STORE" -ForegroundColor Cyan
Write-Host "Opening MLflow UI at http://127.0.0.1:5000" -ForegroundColor Green
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Start MLflow UI
mlflow ui --backend-store-uri $BACKEND_STORE --host 127.0.0.1 --port 5000
