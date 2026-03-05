"""
DataLoader utilities for IACD.
"""

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from .datasets import PoppyDataset, VisDroneDataset, COD10KDataset, collate_fn, collate_fn_cod10k
from .transforms import get_train_transforms, get_val_transforms


def create_dataloader(dataset_name, root, split, batch_size, num_workers=8,
                      image_size=640, augment_level='medium', shuffle=None,
                      drop_last=False, pin_memory=True):
    """
    Create a DataLoader for the specified dataset.
    
    Args:
        dataset_name: 'poppy', 'visdrone', or 'cod10k'
        root: Dataset root directory
        split: 'train', 'val', or 'test'
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Target image size
        augment_level: 'light', 'medium', or 'heavy' (only for training)
        shuffle: Whether to shuffle (default: True for train, False otherwise)
        drop_last: Whether to drop last incomplete batch
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        DataLoader instance
    """
    # Determine if training
    is_train = split == 'train'
    
    # Get transforms
    if is_train:
        transform = get_train_transforms(image_size, augment_level)
    else:
        transform = get_val_transforms(image_size)
    
    # Create dataset
    if dataset_name.lower() == 'poppy':
        dataset = PoppyDataset(root, split, transform, image_size)
        collate = collate_fn
    elif dataset_name.lower() == 'visdrone':
        dataset = VisDroneDataset(root, split, transform, image_size)
        collate = collate_fn
    elif dataset_name.lower() == 'cod10k':
        dataset = COD10KDataset(root, split, transform, image_size)
        collate = collate_fn_cod10k
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Determine shuffle
    if shuffle is None:
        shuffle = is_train
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=drop_last,
        pin_memory=pin_memory
    )
    
    return dataloader


def create_weighted_dataloader(dataset, batch_size, weights=None, num_workers=8,
                               drop_last=False, pin_memory=True):
    """
    Create a DataLoader with weighted sampling.
    Useful for handling class imbalance.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        weights: Sample weights (default: computed from class distribution)
        num_workers: Number of data loading workers
        drop_last: Whether to drop last incomplete batch
        pin_memory: Whether to pin memory
    
    Returns:
        DataLoader instance
    """
    if weights is None:
        # Compute weights based on class distribution
        weights = compute_sample_weights(dataset)
    
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=drop_last,
        pin_memory=pin_memory
    )
    
    return dataloader


def compute_sample_weights(dataset, method='inverse_freq'):
    """
    Compute sample weights for weighted sampling.
    
    Args:
        dataset: Dataset instance
        method: 'inverse_freq' or 'sqrt_inverse_freq'
    
    Returns:
        List of weights (one per sample)
    """
    # Count objects per sample
    num_objects = []
    for i in range(len(dataset)):
        item = dataset[i]
        num_objects.append(item['bboxes'].shape[0])
    
    # Compute weights
    if method == 'inverse_freq':
        # More weight to samples with fewer objects
        max_obj = max(num_objects) + 1
        weights = [max_obj / (n + 1) for n in num_objects]
    elif method == 'sqrt_inverse_freq':
        max_obj = max(num_objects) + 1
        weights = [(max_obj / (n + 1)) ** 0.5 for n in num_objects]
    else:
        weights = [1.0] * len(dataset)
    
    # Normalize
    total = sum(weights)
    weights = [w / total * len(weights) for w in weights]
    
    return weights


def get_dataloaders(config, dataset_name='poppy'):
    """
    Get train, val, and test dataloaders from config.
    
    Args:
        config: Configuration object
        dataset_name: 'poppy', 'visdrone', or 'cod10k'
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Get dataset config
    if dataset_name == 'poppy':
        data_config = config.data.poppy
    elif dataset_name == 'visdrone':
        data_config = config.data.visdrone
    elif dataset_name == 'cod10k':
        data_config = config.data.cod10k
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Create dataloaders
    train_loader = create_dataloader(
        dataset_name=dataset_name,
        root=data_config.root,
        split='train',
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        image_size=config.data.image_size,
        augment_level='medium',
        shuffle=True,
        drop_last=True
    )
    
    val_loader = create_dataloader(
        dataset_name=dataset_name,
        root=data_config.root,
        split='val' if dataset_name != 'cod10k' else 'test',
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        image_size=config.data.image_size,
        shuffle=False,
        drop_last=False
    )
    
    test_loader = create_dataloader(
        dataset_name=dataset_name,
        root=data_config.root,
        split='test',
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        image_size=config.data.image_size,
        shuffle=False,
        drop_last=False
    )
    
    return train_loader, val_loader, test_loader
