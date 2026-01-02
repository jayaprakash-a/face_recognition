# Quick Setup Reference

## Windows (PowerShell)

```powershell
# One-time setup
.\activate_env.ps1
conda activate face_recog
.\setup_packages.ps1

# Daily use
conda activate face_recog
```

## Linux/Mac (Bash)

```bash
# One-time setup
chmod +x *.sh
source activate_env.sh
./setup_packages.sh

# Daily use
conda activate face_recog
```

## Common Commands

```bash
# Verify GPU setup
python -c "from src.utils.device import print_device_info; print_device_info()"

# Run tests
pytest tests/ -v

# Check CUDA availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

## Options

### Force CPU-only

```powershell
# Windows
.\setup_packages.ps1 -CpuOnly

# Linux/Mac
./setup_packages.sh --cpu-only
```

### Specific CUDA version

```powershell
# Windows
.\setup_packages.ps1 -CudaVersion 12.4

# Linux/Mac
./setup_packages.sh --cuda-version 12.4
```

## Troubleshooting

| Issue                     | Solution                                                              |
| ------------------------- | --------------------------------------------------------------------- |
| Conda not found           | Use Anaconda PowerShell Prompt (Windows) or `conda init bash` (Linux) |
| GPU not detected          | Check `nvidia-smi`, reinstall with specific CUDA version              |
| Permission denied (Linux) | Run `chmod +x *.sh`                                                   |
| Can't activate in script  | Run `conda activate face_recog` manually after activate_env script    |

See [SCRIPTS_README.md](SCRIPTS_README.md) for full documentation.
