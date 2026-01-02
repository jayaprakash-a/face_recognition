"""
Environment Setup Script for Face Recognition Network.

This script detects GPU availability and installs the appropriate PyTorch version
along with other dependencies. It ensures the project works on both GPU and CPU systems.

Usage:
    python setup_environment.py [--dry-run] [--cuda-version CUDA_VERSION]
"""

import subprocess
import sys
import argparse
import platform
from pathlib import Path


class EnvironmentSetup:
    """Handles environment detection and dependency installation."""
    
    def __init__(self, dry_run: bool = False, cuda_version: str = None):
        """
        Initialize setup.
        
        Args:
            dry_run: If True, only show what would be installed without installing.
            cuda_version: Force specific CUDA version (e.g., '11.8', '12.1', '12.4').
        """
        self.dry_run = dry_run
        self.forced_cuda_version = cuda_version
        self.cuda_available = False
        self.cuda_version = None
        self.system_info = self._get_system_info()
        
    def _get_system_info(self) -> dict:
        """Get system information."""
        return {
            'platform': platform.system(),
            'python_version': platform.python_version(),
            'architecture': platform.machine()
        }
    
    def check_nvidia_gpu(self) -> bool:
        """
        Check if NVIDIA GPU is available using nvidia-smi.
        
        Returns:
            True if NVIDIA GPU is detected, False otherwise.
        """
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                 '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0 and result.stdout.strip():
                print("✓ NVIDIA GPU detected:")
                for line in result.stdout.strip().split('\n'):
                    print(f"  - {line}")
                return True
            else:
                print("✗ No NVIDIA GPU detected")
                return False
                
        except (subprocess.TimeoutExpired, FileNotFoundError):
            print("✗ nvidia-smi not found - no NVIDIA GPU available")
            return False
    
    def detect_cuda_version(self) -> str:
        """
        Detect CUDA version from nvidia-smi.
        
        Returns:
            CUDA version string (e.g., '12.4') or None if not available.
        """
        try:
            result = subprocess.run(
                ['nvidia-smi'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0:
                # Parse CUDA version from nvidia-smi output
                for line in result.stdout.split('\n'):
                    if 'CUDA Version:' in line:
                        # Extract version like "CUDA Version: 12.4"
                        cuda_ver = line.split('CUDA Version:')[1].strip().split()[0]
                        print(f"✓ CUDA Version detected: {cuda_ver}")
                        return cuda_ver
            
            return None
            
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
    
    def get_pytorch_install_command(self) -> tuple:
        """
        Get the appropriate PyTorch installation command.
        
        Returns:
            Tuple of (packages_list, index_url or None)
        """
        packages = ['torch', 'torchvision', 'torchaudio']
        
        if self.cuda_available:
            # Use forced CUDA version or detected version
            cuda_ver = self.forced_cuda_version or self.cuda_version
            
            # Map CUDA versions to PyTorch index URLs
            # Use the closest available PyTorch CUDA version
            if cuda_ver:
                major_minor = '.'.join(cuda_ver.split('.')[:2])
                cuda_major = int(cuda_ver.split('.')[0])
                
                # PyTorch typically supports CUDA 11.8, 12.1, 12.4
                if cuda_major >= 13 or major_minor >= '12.4':
                    pytorch_cuda = 'cu124'  # CUDA 12.4
                elif major_minor >= '12.1':
                    pytorch_cuda = 'cu121'  # CUDA 12.1
                else:
                    pytorch_cuda = 'cu118'  # CUDA 11.8
                
                index_url = f'https://download.pytorch.org/whl/{pytorch_cuda}'
                print(f"✓ Will install PyTorch with CUDA {pytorch_cuda} support")
                return packages, index_url
        
        print("✓ Will install CPU-only PyTorch")
        return packages, None
    
    def install_pytorch(self):
        """Install PyTorch with appropriate CUDA support."""
        packages, index_url = self.get_pytorch_install_command()
        
        cmd = [sys.executable, '-m', 'pip', 'install'] + packages
        if index_url:
            cmd.extend(['--index-url', index_url])
        
        print(f"\nInstalling PyTorch...")
        print(f"Command: {' '.join(cmd)}")
        
        if self.dry_run:
            print("(Dry run - not executing)")
            return True
        
        try:
            result = subprocess.run(cmd, check=True)
            print("✓ PyTorch installed successfully")
            return result.returncode == 0
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install PyTorch: {e}")
            return False
    
    def install_requirements(self):
        """Install other dependencies from requirements.txt."""
        req_file = Path(__file__).parent / 'requirements.txt'
        
        if not req_file.exists():
            print(f"✗ requirements.txt not found at {req_file}")
            return False
        
        # Read requirements.txt and exclude PyTorch packages (already installed)
        pytorch_packages = {'torch', 'torchvision', 'torchaudio'}
        with open(req_file, 'r') as f:
            requirements = [
                line.strip() for line in f
                if line.strip() and not line.startswith('#')
                and not any(pkg in line.lower() for pkg in pytorch_packages)
            ]
        
        if not requirements:
            print("No additional requirements to install")
            return True
        
        cmd = [sys.executable, '-m', 'pip', 'install'] + requirements
        
        print(f"\nInstalling other dependencies from requirements.txt...")
        print(f"Packages: {', '.join(requirements)}")
        
        if self.dry_run:
            print("(Dry run - not executing)")
            return True
        
        try:
            result = subprocess.run(cmd, check=True)
            print("✓ Dependencies installed successfully")
            return result.returncode == 0
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install dependencies: {e}")
            return False
    
    def verify_installation(self):
        """Verify PyTorch installation and CUDA availability."""
        print("\nVerifying installation...")
        
        verification_script = """
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")
"""
        
        if self.dry_run:
            print("(Dry run - skipping verification)")
            return True
        
        try:
            result = subprocess.run(
                [sys.executable, '-c', verification_script],
                capture_output=True,
                text=True,
                check=True
            )
            print(result.stdout)
            return True
        except subprocess.CalledProcessError as e:
            print(f"✗ Verification failed: {e}")
            print(e.stderr)
            return False
    
    def create_device_config(self):
        """Create a device configuration file based on detected hardware."""
        config_content = f"""# Device Configuration (Auto-generated)
# Generated based on system capabilities

CUDA_AVAILABLE = {self.cuda_available}
"""
        
        if self.cuda_available:
            config_content += f"""CUDA_VERSION = "{self.cuda_version}"
DEFAULT_DEVICE = "cuda"
"""
        else:
            config_content += """CUDA_VERSION = None
DEFAULT_DEVICE = "cpu"
"""
        
        config_content += f"""
# System Information
PLATFORM = "{self.system_info['platform']}"
PYTHON_VERSION = "{self.system_info['python_version']}"
ARCHITECTURE = "{self.system_info['architecture']}"
"""
        
        config_file = Path(__file__).parent / 'device_config.py'
        
        if self.dry_run:
            print(f"\nWould create {config_file} with:")
            print(config_content)
            return True
        
        with open(config_file, 'w') as f:
            f.write(config_content)
        
        print(f"✓ Created device configuration: {config_file}")
        return True
    
    def run(self) -> bool:
        """
        Run the complete setup process.
        
        Returns:
            True if setup was successful, False otherwise.
        """
        print("=" * 70)
        print("Face Recognition Network - Environment Setup")
        print("=" * 70)
        
        if self.dry_run:
            print("\n*** DRY RUN MODE - No changes will be made ***\n")
        
        # Step 1: Detect hardware
        print("\n[1/5] Detecting hardware capabilities...")
        self.cuda_available = self.check_nvidia_gpu()
        
        if self.cuda_available:
            self.cuda_version = self.detect_cuda_version()
        
        # Step 2: Show installation plan
        print("\n[2/5] Installation plan:")
        packages, index_url = self.get_pytorch_install_command()
        if index_url:
            print(f"  - PyTorch (CUDA-enabled) from {index_url}")
        else:
            print(f"  - PyTorch (CPU-only)")
        print(f"  - Additional dependencies from requirements.txt")
        
        # Step 3: Install PyTorch
        print("\n[3/5] Installing PyTorch...")
        if not self.install_pytorch():
            print("\n✗ Setup failed during PyTorch installation")
            return False
        
        # Step 4: Install other requirements
        print("\n[4/5] Installing other dependencies...")
        if not self.install_requirements():
            print("\n✗ Setup failed during dependency installation")
            return False
        
        # Step 5: Verify and create config
        print("\n[5/5] Finalizing setup...")
        if not self.verify_installation():
            print("\n✗ Setup failed during verification")
            return False
        
        self.create_device_config()
        
        print("\n" + "=" * 70)
        print("✓ Environment setup completed successfully!")
        print("=" * 70)
        
        if self.cuda_available:
            print("\nYour system is configured to use GPU acceleration.")
            print("Models will automatically use CUDA when available.")
        else:
            print("\nYour system is configured for CPU-only execution.")
        
        print("\nNext steps:")
        print("  1. Review the generated device_config.py file")
        print("  2. Run tests: pytest tests/")
        print("  3. Start developing: python src/")
        
        return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Setup environment for Face Recognition Network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Automatic setup based on detected hardware
  python setup_environment.py
  
  # Dry run to see what would be installed
  python setup_environment.py --dry-run
  
  # Force specific CUDA version
  python setup_environment.py --cuda-version 12.1
  
  # Dry run with specific CUDA version
  python setup_environment.py --dry-run --cuda-version 11.8
"""
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be installed without making changes'
    )
    
    parser.add_argument(
        '--cuda-version',
        type=str,
        help='Force specific CUDA version (e.g., 11.8, 12.1, 12.4)'
    )
    
    args = parser.parse_args()
    
    setup = EnvironmentSetup(dry_run=args.dry_run, cuda_version=args.cuda_version)
    success = setup.run()
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
