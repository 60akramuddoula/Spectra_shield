"""
SpectraShield — Image Throughput Measurement (Table 4 = PeriNet Table 3)

Measures throughput (images per second) for image backbones with
SpectraShield FPO obfuscation applied.

Usage:
    python measure_image_throughput.py --backbone resnet18
    python measure_image_throughput.py --all
    python measure_image_throughput.py --all --device cuda:0

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import yaml
import json
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.image_backbones import get_image_backbone
from src.obfuscation.image_fpo import ImageFPO
from src.datasets.cifar10 import get_cifar10_dataloaders


def measure_single(backbone_name: str, config: dict, device: torch.device) -> float:
    """
    Measure throughput (images/sec) for a single image backbone with FPO.

    Includes obfuscation time in the measurement for fair comparison
    with PeriNet Table 3 methodology.
    """
    dataset_cfg = config.get('dataset', {})
    ss_cfg = config.get('spectrashield', {})
    hga_cfg = ss_cfg.get('hga', {})
    fpo_cfg = ss_cfg.get('fpo', {})

    backbone_kwargs = {}
    for bb in config.get('backbones', []):
        if bb['name'] == backbone_name:
            backbone_kwargs = {k: v for k, v in bb.items() if k != 'name'}
            break

    # Create model
    model = get_image_backbone(
        backbone_name,
        num_classes=dataset_cfg.get('num_classes', 10),
        init_alpha=hga_cfg.get('init_alpha', 1.0),
        init_beta=hga_cfg.get('init_beta', 0.0),
        **backbone_kwargs,
    )
    model = model.to(device)
    model.eval()

    # Create FPO obfuscator
    obfuscator = ImageFPO(
        height=dataset_cfg.get('image_size', 32),
        width=dataset_cfg.get('image_size', 32),
        channels=dataset_cfg.get('channels', 3),
        noise_scale=fpo_cfg.get('noise_scale', 0.1),
        noise_amplification=fpo_cfg.get('noise_amplification', 1.0),
        mask_init=fpo_cfg.get('mask_init', 0.0),
    )
    obfuscator = obfuscator.to(device)
    obfuscator.eval()

    # Get test data loader
    batch_size = config.get('training', {}).get('batch_size', 128)
    _, test_loader = get_cifar10_dataloaders(
        batch_size=batch_size,
        num_workers=0,  # Single-threaded for consistent measurement
    )

    eval_cfg = config.get('evaluation', {})
    warmup_batches = eval_cfg.get('throughput_warmup_batches', 10)
    measure_batches = eval_cfg.get('throughput_measure_batches', 50)

    batch_iter = iter(test_loader)

    # ── Warm-up phase ──
    for _ in range(warmup_batches):
        try:
            images, _ = next(batch_iter)
        except StopIteration:
            batch_iter = iter(test_loader)
            images, _ = next(batch_iter)

        images = images.to(device)
        with torch.no_grad():
            obf = obfuscator(images)
            _ = model(obf)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # ── Measurement phase ──
    total_images = 0
    start_time = time.time()

    for _ in range(measure_batches):
        try:
            images, _ = next(batch_iter)
        except StopIteration:
            batch_iter = iter(test_loader)
            images, _ = next(batch_iter)

        images = images.to(device)
        with torch.no_grad():
            obf = obfuscator(images)
            _ = model(obf)

        total_images += images.size(0)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.time() - start_time
    throughput = total_images / elapsed

    return throughput


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Image Throughput Measurement')
    parser.add_argument('--backbone', type=str, default=None,
                       choices=['alexnet', 'vgg16', 'resnet18', 'densenet121', 'vit'])
    parser.add_argument('--all', action='store_true', help='Measure all backbones')
    parser.add_argument('--config', type=str, default='configs/cifar10.yaml')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output', type=str, default='results/image_throughput.json')
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    backbones = ['alexnet', 'vgg16', 'resnet18', 'densenet121', 'vit'] if args.all else [args.backbone]

    if not args.all and args.backbone is None:
        print("Error: specify --backbone or --all")
        return

    results = {}
    print(f"\nDevice: {device}")
    print("=" * 50)

    for bb in backbones:
        print(f"Measuring throughput: {bb}...")
        try:
            throughput = measure_single(bb, config, device)
            results[bb] = round(throughput, 1)
            print(f"  {bb}: {throughput:.1f} images/sec")
        except Exception as e:
            print(f"  {bb}: ERROR — {e}")
            results[bb] = None

    # Save results
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 50}")
    print("Image throughput results:")
    for bb, tp in results.items():
        print(f"  {bb:>12s}: {tp} images/sec")
    print(f"\nSaved to {args.output}")


if __name__ == '__main__':
    main()
