"""
Download CCFv3 NRRD files required for visualization.
"""
import os
import sys
import requests
from pathlib import Path
from tqdm import tqdm

# Define paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RESOURCES_DIR = BASE_DIR / 'resources'

# CCFv3 download URLs
# These are the official Allen Brain Atlas CCFv3 files
CCFV3_BASE_URL = "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf"

ANNOTATION_URL = f"{CCFV3_BASE_URL}/annotation/ccf_2017/annotation_25.nrrd"
TEMPLATE_URL = f"{CCFV3_BASE_URL}/template/ccf_2017/template_25.nrrd"

# Local file paths
ANNOTATION_FILE = DATA_DIR / 'annotation_25.nrrd'
TEMPLATE_FILE = DATA_DIR / 'template_25.nrrd'


def download_file(url, output_path, chunk_size=8192):
    """Download a file with progress bar."""
    print(f"Downloading: {url}")
    print(f"Output: {output_path}")
    
    # Create data directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=(30, 300))  # 30s connect, 300s read timeout for large files
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(output_path, 'wb') as f, tqdm(
            desc=output_path.name,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"✓ Successfully downloaded: {output_path}")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"✗ Error downloading {url}: {e}")
        return False


def download_ccfv3_files():
    """Download required CCFv3 NRRD files."""
    print("=" * 60)
    print("CCFv3 Resource Downloader")
    print("=" * 60)
    
    # Check if files already exist
    files_to_download = []
    
    if not ANNOTATION_FILE.exists():
        files_to_download.append((ANNOTATION_URL, ANNOTATION_FILE))
    else:
        print(f"✓ Annotation file already exists: {ANNOTATION_FILE}")
    
    if not TEMPLATE_FILE.exists():
        files_to_download.append((TEMPLATE_URL, TEMPLATE_FILE))
    else:
        print(f"✓ Template file already exists: {TEMPLATE_FILE}")
    
    if not files_to_download:
        print("\nAll required files are already downloaded!")
        return
    
    print(f"\nDownloading {len(files_to_download)} file(s)...\n")
    
    success_count = 0
    for url, output_path in files_to_download:
        if download_file(url, output_path):
            success_count += 1
    
    print("\n" + "=" * 60)
    if success_count == len(files_to_download):
        print("✓ All files downloaded successfully!")
    else:
        print(f"⚠ Downloaded {success_count}/{len(files_to_download)} files")
    print("=" * 60)


if __name__ == '__main__':
    download_ccfv3_files()

