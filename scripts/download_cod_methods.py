#!/usr/bin/env python
"""
Download COD (Camouflaged Object Detection) method pretrained models.
- SINet-V2: Fan et al., IEEE TPAMI 2022
- FEDER: He et al., CVPR 2023
"""

import os
import sys
from pathlib import Path
import subprocess

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Download directory
COD_DIR = project_root / "checkpoints" / "cod_methods"
COD_DIR.mkdir(parents=True, exist_ok=True)

# Model download links (Google Drive)
MODELS = {
    "sinet_v2": {
        "name": "SINet-V2",
        "paper": "Fan et al., IEEE TPAMI 2022",
        "gdrive_id": "1D3RKQ8Nzd0ArV_c47StVKEuaoYTwnclR",
        "filename": "Net_epoch_best.pth",
        "save_as": "sinet_v2.pth",
        "github": "https://github.com/GewelsJI/SINet-V2"
    },
    "feder": {
        "name": "FEDER",
        "paper": "He et al., CVPR 2023",
        "gdrive_id": "1MONpM9auqGlRoyaOKUe6wJgLZ-E6A4Dc",
        "filename": "FEDER.pth",
        "save_as": "feder.pth",
        "github": "https://github.com/ChunmingHe/FEDER"
    }
}


def download_from_gdrive(file_id, output_path):
    """Download file from Google Drive using gdown."""
    try:
        import gdown
    except ImportError:
        print("Installing gdown...")
        subprocess.run([sys.executable, "-m", "pip", "install", "gdown"], check=True)
        import gdown
    
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading from: {url}")
    gdown.download(url, str(output_path), quiet=False)
    return output_path.exists()


def clone_repo(github_url, target_dir):
    """Clone a GitHub repository."""
    if target_dir.exists():
        print(f"Repository already exists: {target_dir}")
        return True
    
    print(f"Cloning {github_url}...")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", github_url, str(target_dir)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"Error cloning: {result.stderr}")
        return False
    return True


def main():
    print("=" * 60)
    print("Downloading COD Method Pretrained Models")
    print("=" * 60)
    
    # Clone repositories for model code
    repos_dir = project_root / "external"
    repos_dir.mkdir(exist_ok=True)
    
    # Clone SINet-V2
    print("\n[1/4] Cloning SINet-V2 repository...")
    sinet_dir = repos_dir / "SINet-V2"
    if clone_repo("https://github.com/GewelsJI/SINet-V2.git", sinet_dir):
        print("✓ SINet-V2 repository cloned")
    
    # Clone FEDER
    print("\n[2/4] Cloning FEDER repository...")
    feder_dir = repos_dir / "FEDER"
    if clone_repo("https://github.com/ChunmingHe/FEDER.git", feder_dir):
        print("✓ FEDER repository cloned")
    
    # Download SINet-V2 weights
    print("\n[3/4] Downloading SINet-V2 pretrained weights...")
    sinet_path = COD_DIR / MODELS["sinet_v2"]["save_as"]
    if sinet_path.exists():
        print(f"✓ SINet-V2 weights already exist: {sinet_path}")
    else:
        if download_from_gdrive(MODELS["sinet_v2"]["gdrive_id"], sinet_path):
            print(f"✓ SINet-V2 weights downloaded: {sinet_path}")
        else:
            print("✗ Failed to download SINet-V2 weights")
    
    # Download FEDER weights
    print("\n[4/4] Downloading FEDER pretrained weights...")
    feder_path = COD_DIR / MODELS["feder"]["save_as"]
    if feder_path.exists():
        print(f"✓ FEDER weights already exist: {feder_path}")
    else:
        if download_from_gdrive(MODELS["feder"]["gdrive_id"], feder_path):
            print(f"✓ FEDER weights downloaded: {feder_path}")
        else:
            print("✗ Failed to download FEDER weights")
    
    # Summary
    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    print(f"\nRepositories cloned to: {repos_dir}")
    print(f"Model weights saved to: {COD_DIR}")
    
    for key, info in MODELS.items():
        path = COD_DIR / info["save_as"]
        status = "✓" if path.exists() else "✗"
        size = f"{path.stat().st_size / 1e6:.1f} MB" if path.exists() else "Not found"
        print(f"  {status} {info['name']}: {size}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
