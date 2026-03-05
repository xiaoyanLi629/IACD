"""
Download and prepare VisDrone dataset.
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


VISDRONE_URLS = {
    'train': 'https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-train.zip',
    'val': 'https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-val.zip',
    'test': 'https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-test-dev.zip',
}


def download_file(url, save_path, chunk_size=8192):
    """
    Download file with progress bar.
    
    Args:
        url: URL to download
        save_path: Path to save file
        chunk_size: Download chunk size
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading {url}")
    print(f"Saving to {save_path}")
    
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(save_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=save_path.name) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    
    print(f"Downloaded {save_path}")


def extract_zip(zip_path, extract_dir):
    """
    Extract zip file.
    
    Args:
        zip_path: Path to zip file
        extract_dir: Directory to extract to
    """
    print(f"Extracting {zip_path} to {extract_dir}")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    
    print(f"Extracted to {extract_dir}")


def convert_visdrone_to_yolo(visdrone_dir, output_dir):
    """
    Convert VisDrone annotations to YOLO format.
    
    VisDrone format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    YOLO format: <class> <x_center> <y_center> <width> <height> (normalized)
    
    Args:
        visdrone_dir: VisDrone dataset directory
        output_dir: Output directory for YOLO format
    """
    from PIL import Image
    
    visdrone_dir = Path(visdrone_dir)
    output_dir = Path(output_dir)
    
    for split in ['train', 'val', 'test']:
        split_name = {
            'train': 'VisDrone2019-DET-train',
            'val': 'VisDrone2019-DET-val',
            'test': 'VisDrone2019-DET-test-dev'
        }[split]
        
        images_dir = visdrone_dir / split_name / 'images'
        annot_dir = visdrone_dir / split_name / 'annotations'
        
        if not images_dir.exists():
            print(f"Skipping {split}: {images_dir} not found")
            continue
        
        out_images = output_dir / split / 'images'
        out_labels = output_dir / split / 'labels'
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        
        print(f"Converting {split} split...")
        
        image_files = list(images_dir.glob('*.jpg'))
        for img_path in tqdm(image_files, desc=split):
            # Get image size
            with Image.open(img_path) as img:
                w, h = img.size
            
            # Read annotation
            annot_path = annot_dir / (img_path.stem + '.txt')
            
            yolo_labels = []
            if annot_path.exists():
                with open(annot_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split(',')
                        if len(parts) >= 6:
                            x, y, bw, bh = map(int, parts[:4])
                            category = int(parts[5])
                            
                            # Skip ignored regions (category 0) and invalid boxes
                            if category == 0 or bw <= 0 or bh <= 0:
                                continue
                            
                            # Convert to YOLO format (0-indexed classes)
                            x_center = (x + bw / 2) / w
                            y_center = (y + bh / 2) / h
                            width = bw / w
                            height = bh / h
                            
                            yolo_labels.append(f"{category - 1} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            
            # Write YOLO label file
            label_path = out_labels / (img_path.stem + '.txt')
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_labels))
            
            # Create symlink or copy image
            out_img = out_images / img_path.name
            if not out_img.exists():
                os.symlink(img_path.absolute(), out_img)
        
        print(f"Converted {len(image_files)} images for {split}")
    
    # Create data.yaml
    yaml_content = f"""
path: {output_dir}
train: train/images
val: val/images
test: test/images

nc: 10
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""
    
    with open(output_dir / 'data.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"Created data.yaml at {output_dir / 'data.yaml'}")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Download and prepare VisDrone dataset')
    parser.add_argument('--save-dir', type=str,
                       default='/root/autodl-fs/poppy/experiment/data/VisDrone',
                       help='Directory to save dataset')
    parser.add_argument('--skip-download', action='store_true',
                       help='Skip download (use existing zip files)')
    parser.add_argument('--skip-extract', action='store_true',
                       help='Skip extraction (use existing extracted files)')
    parser.add_argument('--convert-only', action='store_true',
                       help='Only convert to YOLO format')
    
    args = parser.parse_args()
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    if not args.skip_download and not args.convert_only:
        # Download datasets
        for split, url in VISDRONE_URLS.items():
            zip_path = save_dir / f'VisDrone2019-DET-{split}.zip'
            
            if not zip_path.exists():
                try:
                    download_file(url, zip_path)
                except Exception as e:
                    print(f"Failed to download {split}: {e}")
                    print(f"Please download manually from: {url}")
                    print(f"And save to: {zip_path}")
    
    if not args.skip_extract and not args.convert_only:
        # Extract datasets
        for split in ['train', 'val', 'test']:
            zip_path = save_dir / f'VisDrone2019-DET-{split}.zip'
            if zip_path.exists():
                extract_zip(zip_path, save_dir)
    
    # Convert to YOLO format
    yolo_dir = save_dir / 'yolo_format'
    convert_visdrone_to_yolo(save_dir, yolo_dir)
    
    print("\nVisDrone dataset preparation complete!")
    print(f"Dataset saved to: {save_dir}")
    print(f"YOLO format saved to: {yolo_dir}")


if __name__ == '__main__':
    main()
