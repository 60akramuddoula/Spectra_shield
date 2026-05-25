"""
SpectraShield — Throughput Measurement

Measures throughput (sentences per second) for text backbones.
Matches PeriNet Table 7 benchmarking methodology.

Usage:
    python measure_throughput.py --backbone bilstm
    python measure_throughput.py --all
    python measure_throughput.py --backbone bert --device cuda:0

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import yaml
import json
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.text_backbones import get_text_backbone, is_transformer_model
from src.obfuscation.text_fpo import TextFPO
from src.datasets.fiqa import get_fiqa_dataloaders
from src.utils.metrics import measure_throughput


def measure_single(backbone_name, config, device):
    """Measure throughput for a single backbone."""
    dataset_cfg = config.get('dataset', {})
    ss_cfg = config.get('spectrashield', {})
    hga_cfg = ss_cfg.get('hga', {})
    fpo_cfg = ss_cfg.get('fpo', {})

    backbone_kwargs = {}
    for bb in config.get('backbones', []):
        if bb['name'] == backbone_name:
            backbone_kwargs = {k: v for k, v in bb.items() if k != 'name'}
            break

    is_transformer = is_transformer_model(backbone_name)

    # Create model
    model = get_text_backbone(
        backbone_name, dataset_cfg.get('num_classes', 3),
        hga_cfg.get('init_alpha', 1.0), hga_cfg.get('init_beta', 0.0),
        **backbone_kwargs,
    )
    model = model.to(device)
    model.eval()

    # Create obfuscator
    embed_dim = model.get_embedding_dim()
    obfuscator = TextFPO(
        embed_dim, fpo_cfg.get('noise_scale', 0.1),
        fpo_cfg.get('noise_amplification', 1.0),
        fpo_cfg.get('mask_init', 0.0), fpo_cfg.get('use_cayley', True),
    )
    obfuscator = obfuscator.to(device)
    obfuscator.eval()

    # Get data loader
    batch_size = 32
    _, test_loader, _ = get_fiqa_dataloaders(
        backbone_name=backbone_name,
        batch_size=batch_size,
        num_workers=0,
    )

    # Measure throughput
    eval_cfg = config.get('evaluation', {})
    warmup = eval_cfg.get('throughput_warmup_batches', 10)
    measure = eval_cfg.get('throughput_measure_batches', 50)

    # We need a custom throughput measure that includes the TextFPO
    # Since TextFPO operates on embeddings, we wrap the model
    class WrappedModel(torch.nn.Module):
        def __init__(self, model, obfuscator):
            super().__init__()
            self.model = model
            self.obfuscator = obfuscator

        @torch.no_grad()
        def forward(self, input_ids, attention_mask=None):
            if hasattr(self.model, 'embedding'):
                emb = self.model.embedding(input_ids)
            elif hasattr(self.model, 'bert'):
                emb = self.model.bert.embeddings(input_ids)
            elif hasattr(self.model, 'roberta'):
                emb = self.model.roberta.embeddings(input_ids)
            else:
                return self.model(input_ids, attention_mask)

            emb_obf = self.obfuscator(emb)
            # Forward rest of model
            from src.utils.training import _forward_with_embeddings
            return _forward_with_embeddings(self.model, emb_obf, attention_mask)

    wrapped = WrappedModel(model, obfuscator).to(device)
    wrapped.eval()

    # Custom throughput measurement for text (handles dict batches)
    import time

    batch_iter = iter(test_loader)

    # Warmup
    for _ in range(min(warmup, len(test_loader))):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(test_loader)
            batch = next(batch_iter)
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        with torch.no_grad():
            _ = wrapped(ids, mask)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure
    total_samples = 0
    start = time.time()

    for _ in range(min(measure, len(test_loader) * 3)):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(test_loader)
            batch = next(batch_iter)
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        with torch.no_grad():
            _ = wrapped(ids, mask)
        total_samples += ids.size(0)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.time() - start
    throughput = total_samples / elapsed

    return throughput


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Throughput Measurement')
    parser.add_argument('--backbone', type=str, default=None,
                       choices=['bilstm', 'textcnn', 'transenc', 'bert', 'roberta'])
    parser.add_argument('--all', action='store_true', help='Measure all backbones')
    parser.add_argument('--config', type=str, default='configs/fiqa.yaml')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output', type=str, default='results/throughput.json')
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    backbones = ['bilstm', 'textcnn', 'transenc', 'bert', 'roberta'] if args.all else [args.backbone]

    if not args.all and args.backbone is None:
        print("Error: specify --backbone or --all")
        return

    results = {}
    for bb in backbones:
        print(f"\nMeasuring throughput: {bb}...")
        try:
            throughput = measure_single(bb, config, device)
            results[bb] = round(throughput, 1)
            print(f"  {bb}: {throughput:.1f} sentences/sec")
        except Exception as e:
            print(f"  {bb}: ERROR — {e}")
            results[bb] = None

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
