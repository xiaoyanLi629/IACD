"""
Download baseline model weights.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def download_yolo_models(save_dir):
    """
    Download YOLO model weights.
    
    Args:
        save_dir: Directory to save weights
    """
    from ultralytics import YOLO
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    models = [
        'yolov8n.pt',
        'yolov8s.pt',
        'yolov8m.pt',
        'yolov11n.pt',
        'yolov11s.pt',
        'yolov11m.pt',
    ]
    
    print("Downloading YOLO models...")
    for model_name in models:
        print(f"  Downloading {model_name}...")
        try:
            model = YOLO(model_name)
            # The model is automatically downloaded to ~/.cache/ultralytics
            # Copy to our save directory
            import shutil
            cache_path = Path.home() / '.cache' / 'ultralytics' / model_name
            if cache_path.exists():
                shutil.copy(cache_path, save_dir / model_name)
                print(f"    Saved to {save_dir / model_name}")
            else:
                print(f"    Model loaded but cache path not found")
        except Exception as e:
            print(f"    Failed: {e}")
    
    print("Done downloading YOLO models!")


def download_rtdetr_models(save_dir):
    """
    Download RT-DETR model weights.
    
    Args:
        save_dir: Directory to save weights
    """
    from ultralytics import RTDETR
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    models = [
        'rtdetr-l.pt',
        'rtdetr-x.pt',
    ]
    
    print("Downloading RT-DETR models...")
    for model_name in models:
        print(f"  Downloading {model_name}...")
        try:
            model = RTDETR(model_name)
            print(f"    Downloaded {model_name}")
        except Exception as e:
            print(f"    Failed: {e}")
    
    print("Done downloading RT-DETR models!")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Download baseline models')
    parser.add_argument('--save-dir', type=str, 
                       default='/root/autodl-fs/poppy/checkpoints/baselines',
                       help='Directory to save model weights')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['yolo', 'rtdetr'],
                       help='Models to download (yolo, rtdetr)')
    
    args = parser.parse_args()
    
    if 'yolo' in args.models:
        download_yolo_models(args.save_dir)
    
    if 'rtdetr' in args.models:
        download_rtdetr_models(args.save_dir)
    
    print("\nAll downloads complete!")
    print(f"Models saved to: {args.save_dir}")


if __name__ == '__main__':
    main()
