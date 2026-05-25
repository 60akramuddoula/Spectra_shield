"""
SpectraShield — FiQA Text Training Entry Point

Usage:
    python train_text.py --backbone bilstm
    python train_text.py --backbone bert --config configs/fiqa.yaml
    python train_text.py --backbone roberta --device cuda:0

Trains a SpectraShield-equipped text backbone on FiQA sentiment analysis.

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.text_backbones import get_text_backbone, is_transformer_model
from src.obfuscation.text_fpo import TextFPO
from src.datasets.fiqa import get_fiqa_dataloaders
from src.utils.training import train_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — FiQA Training')
    parser.add_argument('--backbone', type=str, required=True,
                       choices=['bilstm', 'textcnn', 'transenc', 'bert', 'roberta'],
                       help='Backbone architecture')
    parser.add_argument('--config', type=str, default='configs/fiqa.yaml',
                       help='Path to config file')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda:0, cpu, etc.)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                       help='Override learning rate')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    config['backbone_name'] = args.backbone

    # Determine training config based on model type
    is_transformer = is_transformer_model(args.backbone)
    training_key = 'training_transformer' if is_transformer else 'training_standard'
    training_cfg = config.get(training_key, {})

    # Override from CLI
    if args.epochs is not None:
        training_cfg['epochs'] = args.epochs
        config[training_key] = training_cfg
    if args.batch_size is not None:
        training_cfg['batch_size'] = args.batch_size
        config[training_key] = training_cfg
    if args.lr is not None:
        training_cfg['learning_rate'] = args.lr
        config[training_key] = training_cfg

    # Set seed
    seed = config.get('training_common', {}).get('seed', 42)
    set_seed(seed)

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Using device: {device}")

    # Dataset
    dataset_cfg = config.get('dataset', {})

    # Get backbone-specific config
    backbone_kwargs = {}
    for bb in config.get('backbones', []):
        if bb['name'] == args.backbone:
            backbone_kwargs = {k: v for k, v in bb.items() if k != 'name'}
            break

    tokenizer_name = backbone_kwargs.get('pretrained', None)

    train_loader, test_loader, vocab = get_fiqa_dataloaders(
        backbone_name=args.backbone,
        batch_size=training_cfg.get('batch_size', 32),
        max_seq_length=dataset_cfg.get('max_seq_length', 128),
        num_workers=config.get('training_common', {}).get('num_workers', 4),
        vocab_size=dataset_cfg.get('vocab_size', 30000),
        pos_thresh=dataset_cfg.get('positive_threshold', 0.3),
        neg_thresh=dataset_cfg.get('negative_threshold', -0.3),
        tokenizer_name=tokenizer_name,
    )

    # Model
    ss_cfg = config.get('spectrashield', {})
    hga_cfg = ss_cfg.get('hga', {})

    actual_vocab_size = len(vocab) if vocab is not None else dataset_cfg.get('vocab_size', 30000)

    model = get_text_backbone(
        name=args.backbone,
        num_classes=dataset_cfg.get('num_classes', 3),
        init_alpha=hga_cfg.get('init_alpha', 1.0),
        init_beta=hga_cfg.get('init_beta', 0.0),
        vocab_size=actual_vocab_size,
        **backbone_kwargs,
    )

    # Determine embedding dimension for TextFPO
    embed_dim = model.get_embedding_dim()

    # FPO Obfuscator (text mode)
    fpo_cfg = ss_cfg.get('fpo', {})
    obfuscator = TextFPO(
        embed_dim=embed_dim,
        noise_scale=fpo_cfg.get('noise_scale', 0.1),
        noise_amplification=fpo_cfg.get('noise_amplification', 1.0),
        mask_init=fpo_cfg.get('mask_init', 0.0),
        use_cayley=fpo_cfg.get('use_cayley', True),
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    fpo_params = sum(p.numel() for p in obfuscator.parameters())
    print(f"Backbone: {args.backbone} — {total_params:,} parameters")
    print(f"TextFPO (embed_dim={embed_dim}): {fpo_params:,} parameters")

    # Save directory
    save_dir = os.path.join(
        config.get('output', {}).get('checkpoint_dir', 'results/checkpoints/fiqa'),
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
        modality='text',
        save_dir=save_dir,
    )

    print(f"\n{'='*60}")
    print(f"FiQA — {args.backbone} — Final Results")
    print(f"Best F1 (macro): {results['best_metric']:.2f}%")
    print(f"Best epoch: {results['best_epoch']}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
