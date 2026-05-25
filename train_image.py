"""
SpectraShield — Unified Image Training Entry Point

Supports all 5 datasets: CIFAR-10, MNIST, LFW, AT&T, MedMNIST.

Usage:
    python train_image.py --backbone resnet18 --dataset cifar10
    python train_image.py --backbone vgg16 --dataset mnist
    python train_image.py --backbone alexnet --dataset lfw
    python train_image.py --backbone densenet121 --dataset att
    python train_image.py --backbone vit --dataset medmnist

Trains a SpectraShield-equipped backbone on the selected dataset with FPO obfuscation.

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import random

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.image_backbones import get_image_backbone
from src.obfuscation.image_fpo import ImageFPO
from src.datasets.all_image_datasets import get_image_dataloaders, DATASET_NUM_CLASSES
from src.utils.training import train_model


SUPPORTED_DATASETS = ['cifar10', 'mnist', 'lfw', 'att', 'medmnist']
SUPPORTED_BACKBONES = ['alexnet', 'vgg16', 'resnet18', 'densenet121', 'vit']


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Image Training')
    parser.add_argument('--backbone', type=str, required=True,
                       choices=SUPPORTED_BACKBONES,
                       help='Backbone architecture')
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=SUPPORTED_DATASETS,
                       help='Dataset to train on (default: cifar10)')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file (auto-detected if not provided)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda:0, cpu, etc.)')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Data storage directory')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                       help='Override learning rate')
    args = parser.parse_args()

    # Auto-detect config if not provided
    config_path = args.config
    if config_path is None:
        config_path = f'configs/{args.dataset}.yaml'
        if not os.path.exists(config_path):
            config_path = 'configs/cifar10.yaml'  # fallback
            print(f"  Config for '{args.dataset}' not found, using: {config_path}")

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Override from CLI
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['learning_rate'] = args.lr

    config['backbone_name'] = args.backbone
    config['dataset_name'] = args.dataset

    # Set seed
    seed = config.get('training', {}).get('seed', 42)
    set_seed(seed)

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"{'='*60}")
    print(f"SpectraShield — Training {args.backbone} on {args.dataset.upper()}")
    print(f"{'='*60}")
    print(f"Using device: {device}")

    # Dataset
    dataset_cfg = config.get('dataset', {})
    training_cfg = config.get('training', {})

    train_loader, test_loader, num_classes = get_image_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=training_cfg.get('batch_size', 128),
        num_workers=training_cfg.get('num_workers', 4),
        augment=True,
    )

    # Model
    ss_cfg = config.get('spectrashield', {})
    hga_cfg = ss_cfg.get('hga', {})

    # Get backbone-specific kwargs for ViT
    backbone_kwargs = {}
    for bb in config.get('backbones', []):
        if bb['name'] == args.backbone:
            backbone_kwargs = {k: v for k, v in bb.items() if k != 'name'}
            break

    model = get_image_backbone(
        name=args.backbone,
        num_classes=num_classes,
        init_alpha=hga_cfg.get('init_alpha', 1.0),
        init_beta=hga_cfg.get('init_beta', 0.0),
        **backbone_kwargs,
    )

    # FPO Obfuscator
    fpo_cfg = ss_cfg.get('fpo', {})
    obfuscator = ImageFPO(
        height=dataset_cfg.get('image_size', 32),
        width=dataset_cfg.get('image_size', 32),
        channels=dataset_cfg.get('channels', 3),
        noise_scale=fpo_cfg.get('noise_scale', 0.1),
        noise_amplification=fpo_cfg.get('noise_amplification', 1.0),
        mask_init=fpo_cfg.get('mask_init', 0.0),
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    fpo_params = sum(p.numel() for p in obfuscator.parameters())
    print(f"Backbone: {args.backbone} — {total_params:,} parameters")
    print(f"FPO: {fpo_params:,} parameters")
    print(f"Num classes: {num_classes}")

    # Save directory — organized by dataset/backbone
    save_dir = os.path.join(
        config.get('output', {}).get('checkpoint_dir', f'results/checkpoints/{args.dataset}'),
        args.backbone,
    )

    # Train
    results = train_model(
        model=model,
        obfuscator=obfuscator,
        train_loader=train_loader,
        test_loader=test_loader,
        config=config,
        device=device,
        modality='image',
        save_dir=save_dir,
    )

    print(f"\n{'='*60}")
    print(f"{args.dataset.upper()} — {args.backbone} — Final Results")
    print(f"Best accuracy: {results['best_metric']:.2f}%")
    print(f"Best epoch: {results['best_epoch']}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
