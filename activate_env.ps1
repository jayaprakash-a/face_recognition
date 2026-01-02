# Activate Conda Environment Script for PowerShell
# Usage: .\activate_env.ps1

$ErrorActionPreference = "Stop"

$ENV_NAME = "face_recog"

Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "Conda Environment Activation Script" -ForegroundColor Cyan
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

# Check if conda is available
try {
    $condaVersion = & conda --version 2>&1
    Write-Host "✓ Conda found: $condaVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Conda not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Anaconda or Miniconda:" -ForegroundColor Yellow
    Write-Host "  https://www.anaconda.com/download" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Or use Anaconda PowerShell Prompt" -ForegroundColor Yellow
    exit 1
}

# Check if environment exists
$envList = & conda env list 2>&1
if ($envList -match $ENV_NAME) {
    Write-Host "✓ Environment '$ENV_NAME' found" -ForegroundColor Green
    Write-Host ""
    Write-Host "Activating environment..." -ForegroundColor Yellow
    
    # Note: Direct activation doesn't work in scripts, provide instructions
    Write-Host ""
    Write-Host "===============================================" -ForegroundColor Cyan
    Write-Host "To activate the environment, run:" -ForegroundColor Green
    Write-Host "  conda activate $ENV_NAME" -ForegroundColor White
    Write-Host "===============================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Then run the setup script:" -ForegroundColor Yellow
    Write-Host "  .\setup_packages.ps1" -ForegroundColor White
    
} else {
    Write-Host "✗ Environment '$ENV_NAME' not found" -ForegroundColor Red
    Write-Host ""
    Write-Host "Creating environment..." -ForegroundColor Yellow
    
    # Accept TOS for conda channels
    Write-Host "Accepting Anaconda TOS for required channels..." -ForegroundColor Gray
    & conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>&1 | Out-Null
    & conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>&1 | Out-Null
    & conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2 2>&1 | Out-Null
    
    # Create environment
    Write-Host "Creating conda environment with Python 3.10..." -ForegroundColor Yellow
    & conda create -n $ENV_NAME python=3.10 -y
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Environment created successfully" -ForegroundColor Green
        Write-Host ""
        Write-Host "===============================================" -ForegroundColor Cyan
        Write-Host "To activate the environment, run:" -ForegroundColor Green
        Write-Host "  conda activate $ENV_NAME" -ForegroundColor White
        Write-Host "===============================================" -ForegroundColor Cyan
        Write-Host ""
        Write-Host "Then run the setup script:" -ForegroundColor Yellow
        Write-Host "  .\setup_packages.ps1" -ForegroundColor White
    } else {
        Write-Host "✗ Failed to create environment" -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
