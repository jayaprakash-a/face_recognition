# Package Installation Script for PowerShell
# Detects GPU and installs appropriate PyTorch version + requirements.txt
# Usage: .\setup_packages.ps1 [--cpu-only] [--cuda-version 12.4]

param(
    [switch]$CpuOnly = $false,
    [string]$CudaVersion = ""
)

$ErrorActionPreference = "Stop"

Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "Face Recognition Network - Package Setup" -ForegroundColor Cyan
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

# Check if in conda environment
if (-not $env:CONDA_DEFAULT_ENV) {
    Write-Host "✗ No conda environment activated!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please activate the environment first:" -ForegroundColor Yellow
    Write-Host "  conda activate face_recog" -ForegroundColor White
    Write-Host ""
    Write-Host "Or run: .\activate_env.ps1" -ForegroundColor White
    exit 1
}

Write-Host "✓ Conda environment active: $env:CONDA_DEFAULT_ENV" -ForegroundColor Green
Write-Host ""

# Function to check GPU availability
function Test-NvidiaGPU {
    try {
        $nvidiaSmi = & nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1
        if ($LASTEXITCODE -eq 0 -and $nvidiaSmi) {
            return $true, $nvidiaSmi
        }
    } catch {
        return $false, $null
    }
    return $false, $null
}

# Function to get CUDA version from nvidia-smi
function Get-CudaVersion {
    try {
        $nvidiaSmi = & nvidia-smi 2>&1
        if ($nvidiaSmi -match "CUDA Version:\s*(\d+\.\d+)") {
            return $matches[1]
        }
    } catch {
        return $null
    }
    return $null
}

# Step 1: Detect GPU
Write-Host "[1/4] Detecting GPU..." -ForegroundColor Yellow
$hasGPU, $gpuInfo = Test-NvidiaGPU
$cudaAvailable = $false
$detectedCudaVersion = $null

if ($CpuOnly) {
    Write-Host "  ⚠ CPU-only mode forced by flag" -ForegroundColor Yellow
    $hasGPU = $false
} elseif ($hasGPU) {
    Write-Host "  ✓ NVIDIA GPU detected:" -ForegroundColor Green
    $gpuInfo -split "`n" | ForEach-Object {
        Write-Host "    - $_" -ForegroundColor Gray
    }
    $cudaAvailable = $true
    $detectedCudaVersion = Get-CudaVersion
    if ($detectedCudaVersion) {
        Write-Host "  ✓ CUDA Version: $detectedCudaVersion" -ForegroundColor Green
    }
} else {
    Write-Host "  ✗ No NVIDIA GPU detected" -ForegroundColor Gray
    Write-Host "  → Will install CPU-only PyTorch" -ForegroundColor Gray
}
Write-Host ""

# Step 2: Determine PyTorch installation command
Write-Host "[2/4] Determining PyTorch installation..." -ForegroundColor Yellow

$pytorchPackages = "torch torchvision torchaudio"
$indexUrl = $null

if ($cudaAvailable) {
    # Determine CUDA version to use
    $targetCuda = if ($CudaVersion) { 
        $CudaVersion 
    } elseif ($detectedCudaVersion) { 
        $detectedCudaVersion 
    } else { 
        "12.4" 
    }
    
    # Map to PyTorch CUDA versions
    $cudaMajor = [int]($targetCuda -split '\.')[0]
    $cudaMinor = [decimal]($targetCuda)
    
    if ($cudaMajor -ge 13 -or $cudaMinor -ge 12.4) {
        $pytorchCuda = "cu124"
        $cudaLabel = "12.4"
    } elseif ($cudaMinor -ge 12.1) {
        $pytorchCuda = "cu121"
        $cudaLabel = "12.1"
    } else {
        $pytorchCuda = "cu118"
        $cudaLabel = "11.8"
    }
    
    $indexUrl = "https://download.pytorch.org/whl/$pytorchCuda"
    Write-Host "  → Installing PyTorch with CUDA $cudaLabel support" -ForegroundColor Green
    Write-Host "    Index URL: $indexUrl" -ForegroundColor Gray
} else {
    Write-Host "  → Installing CPU-only PyTorch" -ForegroundColor Gray
}
Write-Host ""

# Step 3: Install PyTorch
Write-Host "[3/4] Installing PyTorch..." -ForegroundColor Yellow

$pipCmd = @("pip", "install") + ($pytorchPackages -split ' ')
if ($indexUrl) {
    $pipCmd += @("--index-url", $indexUrl)
}

Write-Host "  Command: $($pipCmd -join ' ')" -ForegroundColor Gray
& $pipCmd[0] $pipCmd[1..($pipCmd.Length-1)]

if ($LASTEXITCODE -ne 0) {
    Write-Host "  ✗ PyTorch installation failed!" -ForegroundColor Red
    exit 1
}

Write-Host "  ✓ PyTorch installed successfully" -ForegroundColor Green
Write-Host ""

# Step 4: Install requirements.txt (excluding PyTorch packages)
Write-Host "[4/4] Installing other dependencies from requirements.txt..." -ForegroundColor Yellow

if (Test-Path "requirements.txt") {
    # Read requirements.txt and filter out PyTorch packages
    $requirements = Get-Content "requirements.txt" | Where-Object {
        $_ -notmatch '^\s*#' -and  # Skip comments
        $_ -notmatch '^\s*$' -and  # Skip empty lines
        $_ -notmatch '^torch' -and  # Skip torch
        $_ -notmatch '^torchvision' -and  # Skip torchvision
        $_ -notmatch '^torchaudio'  # Skip torchaudio
    }
    
    if ($requirements) {
        Write-Host "  Installing: $($requirements.Count) packages" -ForegroundColor Gray
        
        # Install each package
        foreach ($pkg in $requirements) {
            Write-Host "    - $pkg" -ForegroundColor Gray
        }
        
        & pip install $requirements
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "  ✓ Dependencies installed successfully" -ForegroundColor Green
        } else {
            Write-Host "  ⚠ Some dependencies failed to install" -ForegroundColor Yellow
        }
    } else {
        Write-Host "  ℹ No additional packages to install" -ForegroundColor Gray
    }
} else {
    Write-Host "  ⚠ requirements.txt not found" -ForegroundColor Yellow
}
Write-Host ""

# Step 5: Verify installation
Write-Host "Verifying installation..." -ForegroundColor Yellow

$verifyScript = @"
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'Device count: {torch.cuda.device_count()}')
    print(f'Device name: {torch.cuda.get_device_name(0)}')
else:
    print('Running on CPU')
"@

& python -c $verifyScript

Write-Host ""
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "✓ Package installation completed!" -ForegroundColor Green
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

if ($cudaAvailable) {
    Write-Host "Your system is configured to use GPU acceleration." -ForegroundColor Green
} else {
    Write-Host "Your system is configured for CPU-only execution." -ForegroundColor Gray
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Run tests: pytest tests/" -ForegroundColor White
Write-Host "  2. Check device: python -c 'from src.utils.device import print_device_info; print_device_info()'" -ForegroundColor White
Write-Host "  3. Start developing!" -ForegroundColor White
Write-Host ""
