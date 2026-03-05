"""
Dataset classes for IACD training and evaluation.
Supports Poppy, VisDrone, and COD10K datasets.
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image


class PoppyDataset(Dataset):
    """
    Poppy detection dataset in YOLO format.
    
    Directory structure:
    poppy_unified/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
    """
    
    def __init__(self, root, split='train', transform=None, image_size=640):
        """
        Args:
            root: Root directory of dataset
            split: 'train', 'valid', or 'test'
            transform: Albumentations transform
            image_size: Target image size
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.image_size = image_size
        
        # Set up paths
        self.images_dir = self.root / split / 'images'
        self.labels_dir = self.root / split / 'labels'
        
        # Get all image files
        self.image_files = sorted([
            f for f in self.images_dir.iterdir() 
            if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
        ])
        
        self.num_classes = 1
        self.class_names = ['poppy']
        
        print(f"PoppyDataset: Loaded {len(self.image_files)} images from {split} split")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels (YOLO format: class x_center y_center width height)
        label_path = self.labels_dir / (img_path.stem + '.txt')
        bboxes = []
        class_labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        x_center, y_center, width, height = map(float, parts[1:5])
                        bboxes.append([x_center, y_center, width, height])
                        class_labels.append(cls)
        
        bboxes = np.array(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), dtype=np.float32)
        class_labels = np.array(class_labels, dtype=np.int64) if class_labels else np.zeros(0, dtype=np.int64)
        
        # Clip bbox values to valid range [0, 1] and filter invalid boxes
        if len(bboxes) > 0:
            # Clip center coordinates
            bboxes[:, 0] = np.clip(bboxes[:, 0], 0.0, 1.0)  # x_center
            bboxes[:, 1] = np.clip(bboxes[:, 1], 0.0, 1.0)  # y_center
            # Clip width and height
            bboxes[:, 2] = np.clip(bboxes[:, 2], 0.0, 1.0)  # width
            bboxes[:, 3] = np.clip(bboxes[:, 3], 0.0, 1.0)  # height
            
            # Filter out boxes that would extend beyond [0, 1]
            # Ensure x_center - w/2 >= 0 and x_center + w/2 <= 1
            valid_mask = (
                (bboxes[:, 0] - bboxes[:, 2] / 2 >= -0.01) &  # x_min >= 0 (with small tolerance)
                (bboxes[:, 0] + bboxes[:, 2] / 2 <= 1.01) &   # x_max <= 1
                (bboxes[:, 1] - bboxes[:, 3] / 2 >= -0.01) &  # y_min >= 0
                (bboxes[:, 1] + bboxes[:, 3] / 2 <= 1.01) &   # y_max <= 1
                (bboxes[:, 2] > 0.001) &                       # width > 0
                (bboxes[:, 3] > 0.001)                         # height > 0
            )
            bboxes = bboxes[valid_mask]
            class_labels = class_labels[valid_mask]
            
            # Adjust boxes that slightly exceed boundaries
            if len(bboxes) > 0:
                # Ensure x_min and y_min are >= 0
                x_min = bboxes[:, 0] - bboxes[:, 2] / 2
                y_min = bboxes[:, 1] - bboxes[:, 3] / 2
                x_max = bboxes[:, 0] + bboxes[:, 2] / 2
                y_max = bboxes[:, 1] + bboxes[:, 3] / 2
                
                # Clip to [0, 1]
                x_min = np.clip(x_min, 0.0, 1.0)
                y_min = np.clip(y_min, 0.0, 1.0)
                x_max = np.clip(x_max, 0.0, 1.0)
                y_max = np.clip(y_max, 0.0, 1.0)
                
                # Recalculate center and size
                bboxes[:, 0] = (x_min + x_max) / 2  # x_center
                bboxes[:, 1] = (y_min + y_max) / 2  # y_center
                bboxes[:, 2] = x_max - x_min        # width
                bboxes[:, 3] = y_max - y_min        # height
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
            image = transformed['image']
            bboxes = np.array(transformed['bboxes'], dtype=np.float32) if len(transformed['bboxes']) > 0 else np.zeros((0, 4), dtype=np.float32)
            class_labels = np.array(transformed['class_labels'], dtype=np.int64) if len(transformed['class_labels']) > 0 else np.zeros(0, dtype=np.int64)
        else:
            # Default: resize to target size
            image = cv2.resize(image, (self.image_size, self.image_size))
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Convert bboxes from YOLO format to [x1, y1, x2, y2] for loss computation
        if len(bboxes) > 0:
            bboxes_xyxy = self._yolo_to_xyxy(bboxes, self.image_size)
        else:
            bboxes_xyxy = np.zeros((0, 4), dtype=np.float32)
        
        return {
            'image': image,
            'bboxes': torch.from_numpy(bboxes_xyxy),
            'bboxes_yolo': torch.from_numpy(bboxes),
            'labels': torch.from_numpy(class_labels),
            'image_id': idx,
            'image_path': str(img_path)
        }
    
    def _yolo_to_xyxy(self, bboxes, image_size):
        """Convert YOLO format to xyxy format."""
        bboxes_xyxy = np.zeros_like(bboxes)
        bboxes_xyxy[:, 0] = (bboxes[:, 0] - bboxes[:, 2] / 2) * image_size
        bboxes_xyxy[:, 1] = (bboxes[:, 1] - bboxes[:, 3] / 2) * image_size
        bboxes_xyxy[:, 2] = (bboxes[:, 0] + bboxes[:, 2] / 2) * image_size
        bboxes_xyxy[:, 3] = (bboxes[:, 1] + bboxes[:, 3] / 2) * image_size
        return bboxes_xyxy


class VisDroneDataset(Dataset):
    """
    VisDrone detection dataset.
    
    VisDrone annotation format (per line):
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    
    Categories:
    0: ignored regions, 1: pedestrian, 2: people, 3: bicycle, 4: car,
    5: van, 6: truck, 7: tricycle, 8: awning-tricycle, 9: bus, 10: motor
    
    We use categories 1-10 (ignore category 0).
    """
    
    def __init__(self, root, split='train', transform=None, image_size=640, format='yolo'):
        """
        Args:
            root: Root directory of dataset
            split: 'train', 'val', or 'test'
            transform: Albumentations transform
            image_size: Target image size
            format: 'yolo' (converted) or 'original' (VisDrone format)
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.format = format
        
        if format == 'yolo':
            # YOLO format: root/split/images, root/split/labels
            self.images_dir = self.root / split / 'images'
            self.labels_dir = self.root / split / 'labels'
        else:
            # Original VisDrone format
            split_map = {
                'train': 'VisDrone2019-DET-train',
                'val': 'VisDrone2019-DET-val',
                'test': 'VisDrone2019-DET-test-dev'
            }
            split_dir = split_map.get(split, split)
            self.images_dir = self.root / split_dir / 'images'
            self.labels_dir = self.root / split_dir / 'annotations'
        
        # Check if dataset exists
        if not self.images_dir.exists():
            print(f"Warning: VisDrone images directory not found: {self.images_dir}")
            self.image_files = []
        else:
            self.image_files = sorted([
                f for f in self.images_dir.iterdir()
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
        
        self.num_classes = 10
        self.class_names = ['pedestrian', 'people', 'bicycle', 'car', 'van',
                           'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
        
        print(f"VisDroneDataset: Loaded {len(self.image_files)} images from {split} split")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # Load annotations
        label_path = self.labels_dir / (img_path.stem + '.txt')
        bboxes = []
        class_labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    line = line.strip()
                    if not line:
                        continue
                    
                    if self.format == 'yolo':
                        # YOLO format: class_id x_center y_center width height
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center, y_center, width, height = map(float, parts[1:5])
                            bboxes.append([x_center, y_center, width, height])
                            class_labels.append(class_id)
                    else:
                        # Original VisDrone format
                        parts = line.split(',')
                        if len(parts) >= 6:
                            x, y, bw, bh = map(int, parts[:4])
                            category = int(parts[5])
                            
                            # Skip ignored regions (category 0) and invalid boxes
                            if category == 0 or bw <= 0 or bh <= 0:
                                continue
                            
                            # Convert to YOLO format (normalized)
                            x_center = (x + bw / 2) / w
                            y_center = (y + bh / 2) / h
                            width = bw / w
                            height = bh / h
                            
                            bboxes.append([x_center, y_center, width, height])
                            class_labels.append(category - 1)  # 0-indexed
        
        bboxes = np.array(bboxes, dtype=np.float32) if len(bboxes) > 0 else np.zeros((0, 4), dtype=np.float32)
        class_labels = np.array(class_labels, dtype=np.int64) if len(class_labels) > 0 else np.zeros(0, dtype=np.int64)
        
        # Filter and fix invalid bboxes for albumentations
        if len(bboxes) > 0:
            # Calculate x_min, y_min, x_max, y_max from YOLO format
            x_min = bboxes[:, 0] - bboxes[:, 2] / 2
            y_min = bboxes[:, 1] - bboxes[:, 3] / 2
            x_max = bboxes[:, 0] + bboxes[:, 2] / 2
            y_max = bboxes[:, 1] + bboxes[:, 3] / 2
            
            # Filter valid boxes (all coordinates in [0, 1] and box has area)
            valid_mask = (x_min >= 0) & (y_min >= 0) & (x_max <= 1) & (y_max <= 1) & (x_max > x_min) & (y_max > y_min)
            bboxes = bboxes[valid_mask]
            class_labels = class_labels[valid_mask]
            
            # Clamp remaining bboxes
            bboxes = np.clip(bboxes, 0.0, 1.0)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
            image = transformed['image']
            bboxes = np.array(transformed['bboxes'], dtype=np.float32) if len(transformed['bboxes']) > 0 else np.zeros((0, 4), dtype=np.float32)
            class_labels = np.array(transformed['class_labels'], dtype=np.int64) if len(transformed['class_labels']) > 0 else np.zeros(0, dtype=np.int64)
        else:
            image = cv2.resize(image, (self.image_size, self.image_size))
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Convert bboxes
        if len(bboxes) > 0:
            bboxes_xyxy = self._yolo_to_xyxy(bboxes, self.image_size)
        else:
            bboxes_xyxy = np.zeros((0, 4), dtype=np.float32)
        
        return {
            'image': image,
            'bboxes': torch.from_numpy(bboxes_xyxy),
            'bboxes_yolo': torch.from_numpy(bboxes),
            'labels': torch.from_numpy(class_labels),
            'image_id': idx,
            'image_path': str(img_path)
        }
    
    def _yolo_to_xyxy(self, bboxes, image_size):
        """Convert YOLO format to xyxy format."""
        bboxes_xyxy = np.zeros_like(bboxes)
        bboxes_xyxy[:, 0] = (bboxes[:, 0] - bboxes[:, 2] / 2) * image_size
        bboxes_xyxy[:, 1] = (bboxes[:, 1] - bboxes[:, 3] / 2) * image_size
        bboxes_xyxy[:, 2] = (bboxes[:, 0] + bboxes[:, 2] / 2) * image_size
        bboxes_xyxy[:, 3] = (bboxes[:, 1] + bboxes[:, 3] / 2) * image_size
        return bboxes_xyxy


class COD10KDataset(Dataset):
    """
    COD10K camouflaged object detection dataset.
    This is a SEGMENTATION dataset, used only for Hider pretraining.
    
    Directory structure:
    COD10K/
    ├── Imgs/      # RGB images
    ├── GT/        # Ground truth masks
    └── Edge/      # Edge maps (optional)
    """
    
    def __init__(self, root, split='train', transform=None, image_size=640):
        """
        Args:
            root: Root directory (supplementary/)
            split: 'train' or 'test'
            transform: Albumentations transform
            image_size: Target image size
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.image_size = image_size
        
        # Set up paths
        if split == 'train':
            self.data_dir = self.root / 'TrainDataset' / 'COD10K'
        else:
            self.data_dir = self.root / 'TestDataset' / 'COD10K'
        
        self.images_dir = self.data_dir / 'Imgs'
        self.masks_dir = self.data_dir / 'GT'
        self.edges_dir = self.data_dir / 'Edge'
        
        # Get all image files
        if self.images_dir.exists():
            self.image_files = sorted([
                f for f in self.images_dir.iterdir()
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
        else:
            print(f"Warning: COD10K images directory not found: {self.images_dir}")
            self.image_files = []
        
        print(f"COD10KDataset: Loaded {len(self.image_files)} images from {split} split")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load ground truth mask
        mask_path = self.masks_dir / (img_path.stem + '.png')
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            mask = (mask > 127).astype(np.float32)  # Binary mask
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
        
        # Load edge map if available
        edge_path = self.edges_dir / (img_path.stem + '.png')
        if edge_path.exists():
            edge = cv2.imread(str(edge_path), cv2.IMREAD_GRAYSCALE)
            edge = edge.astype(np.float32) / 255.0
        else:
            edge = None
        
        # Resize
        image = cv2.resize(image, (self.image_size, self.image_size))
        mask = cv2.resize(mask, (self.image_size // 8, self.image_size // 8))  # Match P3 size (80x80)
        
        if edge is not None:
            edge = cv2.resize(edge, (self.image_size // 8, self.image_size // 8))
        
        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        
        result = {
            'image': image,
            'mask': mask,  # (1, 80, 80) - can be used as suitability target
            'image_id': idx,
            'image_path': str(img_path)
        }
        
        if edge is not None:
            result['edge'] = torch.from_numpy(edge).unsqueeze(0).float()
        
        return result


class MixedDataset(Dataset):
    """
    Mixed dataset that combines multiple datasets with sampling weights.
    Useful for training with multiple data sources.
    """
    
    def __init__(self, datasets, weights=None):
        """
        Args:
            datasets: List of datasets
            weights: Sampling weights for each dataset (default: proportional to size)
        """
        self.datasets = datasets
        self.cumulative_sizes = []
        
        total = 0
        for d in datasets:
            total += len(d)
            self.cumulative_sizes.append(total)
        
        if weights is None:
            self.weights = [len(d) / total for d in datasets]
        else:
            self.weights = weights
    
    def __len__(self):
        return self.cumulative_sizes[-1]
    
    def __getitem__(self, idx):
        # Find which dataset this index belongs to
        dataset_idx = 0
        for i, size in enumerate(self.cumulative_sizes):
            if idx < size:
                dataset_idx = i
                break
        
        # Get local index
        if dataset_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        
        return self.datasets[dataset_idx][local_idx]


def collate_fn(batch):
    """
    Custom collate function for variable-sized bboxes.
    
    Args:
        batch: List of dicts from dataset
    
    Returns:
        Batched dict with padded tensors
    """
    images = torch.stack([item['image'] for item in batch])
    
    # Find max number of boxes
    max_boxes = max(item['bboxes'].shape[0] for item in batch)
    max_boxes = max(max_boxes, 1)  # At least 1 box
    
    B = len(batch)
    
    # Pad bboxes and labels
    bboxes = torch.zeros(B, max_boxes, 4)
    bboxes_yolo = torch.zeros(B, max_boxes, 4)
    labels = torch.zeros(B, max_boxes, dtype=torch.long)
    num_boxes = torch.zeros(B, dtype=torch.long)
    
    for i, item in enumerate(batch):
        n = item['bboxes'].shape[0]
        if n > 0:
            bboxes[i, :n] = item['bboxes']
            bboxes_yolo[i, :n] = item['bboxes_yolo']
            labels[i, :n] = item['labels']
        num_boxes[i] = n
    
    return {
        'images': images,
        'bboxes': bboxes,
        'bboxes_yolo': bboxes_yolo,
        'labels': labels,
        'num_boxes': num_boxes,
        'image_ids': [item['image_id'] for item in batch],
        'image_paths': [item['image_path'] for item in batch]
    }


def collate_fn_cod10k(batch):
    """
    Collate function for COD10K dataset (segmentation).
    """
    images = torch.stack([item['image'] for item in batch])
    masks = torch.stack([item['mask'] for item in batch])
    
    result = {
        'images': images,
        'masks': masks,
        'image_ids': [item['image_id'] for item in batch],
        'image_paths': [item['image_path'] for item in batch]
    }
    
    if 'edge' in batch[0]:
        edges = torch.stack([item['edge'] for item in batch])
        result['edges'] = edges
    
    return result
