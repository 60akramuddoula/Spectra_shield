"""
SpectraShield — Evaluation Script

Load trained checkpoints and compute metrics on test sets.

Usage:
    python evaluate.py --checkpoint results/checkpoints/cifar10/resnet18/best_model.pt --modality image
    python evaluate.py --checkpoint results/checkpoints/fiqa/bert/best_model.pt --modality text

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import yaml
import json
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.image_backbones import get_image_backbone
from src.models.text_backbones import get_text_backbone, is_transformer_model
from src.obfuscation.image_fpo import ImageFPO
from src.obfuscation.text_fpo import TextFPO
from src.datasets.cifar10 import get_cifar10_dataloaders
from src.datasets.fiqa import get_fiqa_dataloaders
from src.utils.training import evaluate
from src.utils.spectral_utils import visualize_frequency_mask


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--modality', type=str, required=True, choices=['image', 'text'])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--visualize_mask', action='store_true',
                       help='Save mask visualization')
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']
    backbone_name = config.get('backbone_name', 'unknown')

    print(f"Evaluating {backbone_name} ({args.modality}) from {args.checkpoint}")

    if args.modality == 'image':
        # Recreate model and obfuscator
        dataset_cfg = config.get('dataset', {})
        ss_cfg = config.get('spectrashield', {})
        hga_cfg = ss_cfg.get('hga', {})
        fpo_cfg = ss_cfg.get('fpo', {})

        backbone_kwargs = {}
        for bb in config.get('backbones', []):
            if bb['name'] == backbone_name:
                backbone_kwargs = {k: v for k, v in bb.items() if k != 'name'}
                break

        model = get_image_backbone(
            backbone_name, dataset_cfg.get('num_classes', 10),
            hga_cfg.get('init_alpha', 1.0), hga_cfg.get('init_beta', 0.0),
            **backbone_kwargs,
        )
        obfuscator = ImageFPO(
            dataset_cfg.get('image_size', 32), dataset_cfg.get('image_size', 32),
            dataset_cfg.get('channels', 3), fpo_cfg.get('noise_scale', 0.1),
            fpo_cfg.get('noise_amplification', 1.0), fpo_cfg.get('mask_init', 0.0),
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        obfuscator.load_state_dict(checkpoint['obfuscator_state_dict'])
        model.to(device)
        obfuscator.to(device)

        _, test_loader = get_cifar10_dataloaders(
            batch_size=config.get('training', {}).get('batch_size', 128),
            num_workers=0,
        )

        criterion = torch.nn.CrossEntropyLoss()
        results = evaluate(model, obfuscator, test_loader, criterion, device, 'image', 'accuracy')

        print(f"\nResults: {json.dumps(results, indent=2)}")
        print(f"Mask sparsity: {obfuscator.get_mask_sparsity():.3f}")

        if args.visualize_mask:
            save_dir = os.path.dirname(args.checkpoint)
            mask_path = os.path.join(save_dir, 'frequency_mask.png')
            visualize_frequency_mask(obfuscator.mask_logits.squeeze(), save_path=mask_path)
            print(f"Mask visualization saved to: {mask_path}")

    else:  # text
        dataset_cfg = config.get('dataset', {})
        ss_cfg = config.get('spectrashield', {})
        hga_cfg = ss_cfg.get('hga', {})
        fpo_cfg = ss_cfg.get('fpo', {})

        backbone_kwargs = {}
        for bb in config.get('backbones', []):
            if bb['name'] == backbone_name:
                backbone_kwargs = {k: v for k, v in bb.items() if k != 'name'}
                break

        model = get_text_backbone(
            backbone_name, dataset_cfg.get('num_classes', 3),
            hga_cfg.get('init_alpha', 1.0), hga_cfg.get('init_beta', 0.0),
            **backbone_kwargs,
        )

        embed_dim = model.get_embedding_dim()
        obfuscator = TextFPO(
            embed_dim, fpo_cfg.get('noise_scale', 0.1),
            fpo_cfg.get('noise_amplification', 1.0),
            fpo_cfg.get('mask_init', 0.0), fpo_cfg.get('use_cayley', True),
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        obfuscator.load_state_dict(checkpoint['obfuscator_state_dict'])
        model.to(device)
        obfuscator.to(device)

        _, test_loader, _ = get_fiqa_dataloaders(
            backbone_name=backbone_name,
            batch_size=32, num_workers=0,
        )

        criterion = torch.nn.CrossEntropyLoss()
        results = evaluate(model, obfuscator, test_loader, criterion, device, 'text', 'f1_macro')

        print(f"\nResults: {json.dumps(results, indent=2)}")
        print(f"Mask sparsity: {obfuscator.get_mask_sparsity():.3f}")

        if args.visualize_mask:
            save_dir = os.path.dirname(args.checkpoint)
            mask_path = os.path.join(save_dir, 'spectral_mask.png')
            visualize_frequency_mask(obfuscator.mask_logits.squeeze(), save_path=mask_path)
            print(f"Mask visualization saved to: {mask_path}")


if __name__ == '__main__':
    main()
