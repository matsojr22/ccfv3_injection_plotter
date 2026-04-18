"""
Verify that the environment and required files are set up correctly.
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
ANNOTATION_FILE = DATA_DIR / 'annotation_25.nrrd'
TEMPLATE_FILE = DATA_DIR / 'template_25.nrrd'

def check_packages():
    """Check if required packages are installed."""
    print("Checking Python packages...")
    required_packages = [
        'numpy', 'scipy', 'pandas', 'pynrrd', 'pyvista', 
        'skimage', 'trimesh', 'requests', 'tqdm'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'pynrrd':
                __import__('nrrd')
            elif package == 'skimage':
                __import__('skimage')
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing.append(package)
    
    return len(missing) == 0, missing

def check_files():
    """Check if required files exist."""
    print("\nChecking data files...")
    
    files_ok = True
    if ANNOTATION_FILE.exists():
        size_mb = ANNOTATION_FILE.stat().st_size / (1024 * 1024)
        print(f"  ✓ annotation_25.nrrd ({size_mb:.1f} MB)")
    else:
        print(f"  ✗ annotation_25.nrrd (missing - run download_resources.py)")
        files_ok = False
    
    if TEMPLATE_FILE.exists():
        size_mb = TEMPLATE_FILE.stat().st_size / (1024 * 1024)
        print(f"  ✓ template_25.nrrd ({size_mb:.1f} MB)")
    else:
        print(f"  ✗ template_25.nrrd (missing - run download_resources.py)")
        files_ok = False
    
    return files_ok

def main():
    """Run verification checks."""
    print("=" * 60)
    print("CCFv3 Injection Plotter - Setup Verification")
    print("=" * 60)
    
    packages_ok, missing = check_packages()
    files_ok = check_files()
    
    print("\n" + "=" * 60)
    if packages_ok and files_ok:
        print("✓ Setup complete! Ready to run visualize_injections.py")
    else:
        print("⚠ Setup incomplete:")
        if not packages_ok:
            print(f"  - Missing packages: {', '.join(missing)}")
            print("    Run: pip install -r requirements.txt")
        if not files_ok:
            print("  - Missing data files")
            print("    Run: python scripts/download_resources.py")
    print("=" * 60)
    
    return packages_ok and files_ok

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

