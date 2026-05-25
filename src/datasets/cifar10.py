"""
SpectraShield — CIFAR-10 Dataset Loader

Standard CIFAR-10 data loading matching PeriNet's experimental setup.

Settings from paper:
  - CIFAR-10: 60,000 images (50K train + 10K test), 10 classes, 32×32 RGB

Assumed settings (not in paper):
  - Normalization: channel-wise mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]
  - Augmentation: RandomCrop(32, padding=4) + RandomHorizontalFlip
  - Train/test split: standard CIFAR-10 split

Author: SpectraShield Team (ICDM 2026)
"""

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import Tuple


def get_cifar10_transforms(
    mean: list = None,
    std: list = None,
    augment: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get CIFAR-10 train and test transforms.

    Args:
        mean: channel-wise mean for normalization
        std: channel-wise std for normalization
        augment: whether to apply data augmentation to training set

    Returns:
        (train_transform, test_transform)
    """
    if mean is None:
        mean = [0.4914, 0.4822, 0.4465]
    if std is None:
        std = [0.2470, 0.2435, 0.2616]

    if augment:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_transform, test_transform


def get_cifar10_dataloaders(
    data_dir: str = './data',
    batch_size: int = 128,
    num_workers: int = 4,
    mean: list = None,
    std: list = None,
    augment: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create CIFAR-10 train and test data loaders.

    Args:
        data_dir: directory to download/store CIFAR-10
        batch_size: batch size for data loaders
        num_workers: number of data loading workers
        mean: normalization mean
        std: normalization std
        augment: whether to augment training data

    Returns:
        (train_loader, test_loader)
    """
    train_transform, test_transform = get_cifar10_transforms(mean, std, augment)

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader
