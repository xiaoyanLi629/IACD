"""
Data augmentation transforms for IACD.
Uses albumentations for efficient augmentation.
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size=640, augment_level='medium'):
    """
    Get training augmentation transforms.
    
    Args:
        image_size: Target image size
        augment_level: 'light', 'medium', or 'heavy'
    
    Returns:
        Albumentations Compose object
    """
    if augment_level == 'light':
        return A.Compose([
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, 
                         border_mode=cv2.BORDER_CONSTANT, value=114),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    elif augment_level == 'medium':
        return A.Compose([
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(min_height=image_size, min_width=image_size,
                         border_mode=cv2.BORDER_CONSTANT, value=114),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.Blur(blur_limit=3, p=0.2),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    else:  # heavy
        return A.Compose([
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(min_height=image_size, min_width=image_size,
                         border_mode=cv2.BORDER_CONSTANT, value=114),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.RandomRotate90(p=0.1),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=0.5),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0)),
                A.GaussianBlur(blur_limit=3),
                A.MotionBlur(blur_limit=3),
            ], p=0.3),
            A.OneOf([
                A.RandomRain(p=0.1),
                A.RandomFog(p=0.1),
                A.RandomShadow(p=0.1),
            ], p=0.2),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))


def get_val_transforms(image_size=640):
    """
    Get validation/test transforms (no augmentation).
    
    Args:
        image_size: Target image size
    
    Returns:
        Albumentations Compose object
    """
    return A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size,
                     border_mode=cv2.BORDER_CONSTANT, value=114),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))


def get_mosaic_transform(image_size=640):
    """
    Get mosaic augmentation transform.
    This is handled separately as it requires 4 images.
    
    Args:
        image_size: Target image size
    
    Returns:
        Function that applies mosaic augmentation
    """
    def mosaic_augment(images, bboxes_list, labels_list):
        """
        Apply mosaic augmentation.
        
        Args:
            images: List of 4 images
            bboxes_list: List of 4 bbox arrays
            labels_list: List of 4 label arrays
        
        Returns:
            mosaic_image, mosaic_bboxes, mosaic_labels
        """
        s = image_size
        mosaic_image = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        
        # Random center point
        xc, yc = [int(np.random.uniform(s * 0.5, s * 1.5)) for _ in range(2)]
        
        all_bboxes = []
        all_labels = []
        
        for i, (img, bboxes, labels) in enumerate(zip(images, bboxes_list, labels_list)):
            h, w = img.shape[:2]
            
            # Place image in mosaic
            if i == 0:  # top left
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:  # top right
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:  # bottom left
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            elif i == 3:  # bottom right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
            
            mosaic_image[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            
            # Adjust bboxes
            if len(bboxes) > 0:
                padw = x1a - x1b
                padh = y1a - y1b
                
                # Convert from YOLO format to absolute coordinates
                bboxes_abs = bboxes.copy()
                bboxes_abs[:, 0] = (bboxes[:, 0] - bboxes[:, 2] / 2) * w + padw
                bboxes_abs[:, 1] = (bboxes[:, 1] - bboxes[:, 3] / 2) * h + padh
                bboxes_abs[:, 2] = (bboxes[:, 0] + bboxes[:, 2] / 2) * w + padw
                bboxes_abs[:, 3] = (bboxes[:, 1] + bboxes[:, 3] / 2) * h + padh
                
                all_bboxes.append(bboxes_abs)
                all_labels.append(labels)
        
        # Concatenate all bboxes and labels
        if len(all_bboxes) > 0:
            all_bboxes = np.concatenate(all_bboxes, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)
            
            # Clip to mosaic boundaries
            all_bboxes[:, 0::2] = np.clip(all_bboxes[:, 0::2], 0, 2 * s)
            all_bboxes[:, 1::2] = np.clip(all_bboxes[:, 1::2], 0, 2 * s)
            
            # Filter out invalid boxes
            valid = (all_bboxes[:, 2] - all_bboxes[:, 0] > 1) & (all_bboxes[:, 3] - all_bboxes[:, 1] > 1)
            all_bboxes = all_bboxes[valid]
            all_labels = all_labels[valid]
            
            # Convert back to YOLO format
            mosaic_bboxes = np.zeros_like(all_bboxes)
            mosaic_bboxes[:, 0] = (all_bboxes[:, 0] + all_bboxes[:, 2]) / 2 / (2 * s)
            mosaic_bboxes[:, 1] = (all_bboxes[:, 1] + all_bboxes[:, 3]) / 2 / (2 * s)
            mosaic_bboxes[:, 2] = (all_bboxes[:, 2] - all_bboxes[:, 0]) / (2 * s)
            mosaic_bboxes[:, 3] = (all_bboxes[:, 3] - all_bboxes[:, 1]) / (2 * s)
        else:
            mosaic_bboxes = np.zeros((0, 4))
            all_labels = np.zeros(0)
        
        # Resize to target size
        mosaic_image = cv2.resize(mosaic_image, (s, s))
        
        return mosaic_image, mosaic_bboxes, all_labels
    
    return mosaic_augment


class LetterBox:
    """
    Resize image with letterbox padding (preserve aspect ratio).
    """
    
    def __init__(self, new_shape=(640, 640), color=(114, 114, 114), auto=True, 
                 scaleFill=False, scaleup=True, stride=32):
        self.new_shape = new_shape
        self.color = color
        self.auto = auto
        self.scaleFill = scaleFill
        self.scaleup = scaleup
        self.stride = stride
    
    def __call__(self, image, bboxes=None):
        shape = image.shape[:2]  # current shape [height, width]
        
        if isinstance(self.new_shape, int):
            self.new_shape = (self.new_shape, self.new_shape)
        
        # Scale ratio (new / old)
        r = min(self.new_shape[0] / shape[0], self.new_shape[1] / shape[1])
        if not self.scaleup:  # only scale down, do not scale up
            r = min(r, 1.0)
        
        # Compute padding
        ratio = r, r
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = self.new_shape[1] - new_unpad[0], self.new_shape[0] - new_unpad[1]
        
        if self.auto:  # minimum rectangle
            dw, dh = np.mod(dw, self.stride), np.mod(dh, self.stride)
        elif self.scaleFill:  # stretch
            dw, dh = 0.0, 0.0
            new_unpad = (self.new_shape[1], self.new_shape[0])
            ratio = self.new_shape[1] / shape[1], self.new_shape[0] / shape[0]
        
        dw /= 2  # divide padding into 2 sides
        dh /= 2
        
        if shape[::-1] != new_unpad:  # resize
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        image = cv2.copyMakeBorder(image, top, bottom, left, right, 
                                   cv2.BORDER_CONSTANT, value=self.color)
        
        # Adjust bboxes if provided
        if bboxes is not None and len(bboxes) > 0:
            # Bboxes are in YOLO format (x_center, y_center, width, height) normalized
            # Convert to absolute, adjust, convert back
            h, w = shape
            bboxes_abs = bboxes.copy()
            bboxes_abs[:, 0] = bboxes[:, 0] * w * r + left
            bboxes_abs[:, 1] = bboxes[:, 1] * h * r + top
            bboxes_abs[:, 2] = bboxes[:, 2] * w * r
            bboxes_abs[:, 3] = bboxes[:, 3] * h * r
            
            # Normalize to new image size
            new_h, new_w = image.shape[:2]
            bboxes[:, 0] = bboxes_abs[:, 0] / new_w
            bboxes[:, 1] = bboxes_abs[:, 1] / new_h
            bboxes[:, 2] = bboxes_abs[:, 2] / new_w
            bboxes[:, 3] = bboxes_abs[:, 3] / new_h
        
        return image, bboxes
