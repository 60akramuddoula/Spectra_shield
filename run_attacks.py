"""
SpectraShield — Privacy Attack Evaluation (Tables 5 & 6)

Runs Nearest-Neighbor Decoding and Inverse Mapping Model attacks
on trained SpectraShield text models to evaluate privacy guarantees.

Usage:
    python run_attacks.py --backbone bert --checkpoint results/checkpoints/fiqa/bert/best_model.pt
    python run_attacks.py --backbone bilstm --checkpoint results/checkpoints/fiqa/bilstm/best_model.pt
    python run_attacks.py --all_backbones

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import yaml
import json
import torch
import numpy as np
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.text_backbones import get_text_backbone, is_transformer_model
from src.obfuscation.text_fpo import TextFPO
from src.datasets.fiqa import get_fiqa_dataloaders, load_fiqa_data
from src.attacks.nearest_neighbor import NearestNeighborDecodingAttack
from src.attacks.inverse_mapping import InverseMappingModelAttack


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_attacks_for_backbone(
    backbone_name: str,
    config: dict,
    device: torch.device,
    checkpoint_path: str = None,
    compute_bert_score: bool = True,
) -> dict:
    """
    Run both NND and IMA attacks for a single backbone.

    Args:
        backbone_name: model name
        config: experiment config
        device: computation device
        checkpoint_path: path to trained model checkpoint (None = use untrained)
        compute_bert_score: whether to compute BERTScore (slow)

    Returns:
        dict with NND and IMA results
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
    model = get_text_backbone(
        backbone_name,
        num_classes=dataset_cfg.get('num_classes', 3),
        init_alpha=hga_cfg.get('init_alpha', 1.0),
        init_beta=hga_cfg.get('init_beta', 0.0),
        **backbone_kwargs,
    )

    embed_dim = model.get_embedding_dim()

    # Create obfuscator
    obfuscator = TextFPO(
        embed_dim=embed_dim,
        noise_scale=fpo_cfg.get('noise_scale', 0.1),
        noise_amplification=fpo_cfg.get('noise_amplification', 1.0),
        mask_init=fpo_cfg.get('mask_init', 0.0),
        use_cayley=fpo_cfg.get('use_cayley', True),
    )

    # Load checkpoint if available
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"  Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        obfuscator.load_state_dict(ckpt['obfuscator_state_dict'])
    else:
        print(f"  No checkpoint found, using randomly initialized model")

    model = model.to(device)
    obfuscator = obfuscator.to(device)
    model.eval()
    obfuscator.eval()

    # Load data
    tokenizer_name = backbone_kwargs.get('pretrained', None)
    train_loader, test_loader, vocab = get_fiqa_dataloaders(
        backbone_name=backbone_name,
        batch_size=32,
        max_seq_length=dataset_cfg.get('max_seq_length', 128),
        num_workers=0,
        tokenizer_name=tokenizer_name,
    )

    # Load raw texts for evaluation
    train_texts, _, test_texts, _ = load_fiqa_data(
        pos_thresh=dataset_cfg.get('positive_threshold', 0.3),
        neg_thresh=dataset_cfg.get('negative_threshold', -0.3),
    )

    # Determine tokenizer/vocab for decoding
    tok_or_vocab = vocab
    if is_transformer_model(backbone_name):
        from transformers import AutoTokenizer
        tok_name = 'bert-base-uncased' if backbone_name == 'bert' else 'roberta-base'
        tok_or_vocab = AutoTokenizer.from_pretrained(tok_name)

    # ─── Attack 1: Nearest-Neighbor Decoding ───
    print(f"\n  [Attack 1] Nearest-Neighbor Decoding...")
    nnd_attack = NearestNeighborDecodingAttack(model, obfuscator, device)
    nnd_attack.build_reference_bank(train_loader, train_texts, max_samples=1500)
    nnd_results = nnd_attack.attack(
        test_loader, test_texts, max_samples=300,
        compute_bert_score=compute_bert_score,
    )

    # ─── Attack 2: Inverse Mapping Model ───
    print(f"\n  [Attack 2] Inverse Mapping Model...")
    ima_attack = InverseMappingModelAttack(model, obfuscator, device, tok_or_vocab)
    ima_attack.train_decoder(train_loader, epochs=10, max_length=64, max_train_samples=1500)
    ima_results = ima_attack.attack(
        test_loader, test_texts, max_samples=300,
        max_length=64, compute_bert_score=compute_bert_score,
    )

    return {
        'nnd': nnd_results,
        'ima': ima_results,
    }


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Privacy Attack Evaluation')
    parser.add_argument('--backbone', type=str, default=None,
                       choices=['bilstm', 'textcnn', 'transenc', 'bert', 'roberta'])
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to trained checkpoint')
    parser.add_argument('--all_backbones', action='store_true',
                       help='Run attacks for all backbones')
    parser.add_argument('--config', type=str, default='configs/fiqa.yaml')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output', type=str, default='results/attack_results.json')
    parser.add_argument('--no_bertscore', action='store_true',
                       help='Skip BERTScore computation (faster)')
    args = parser.parse_args()

    set_seed(42)

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    if args.all_backbones:
        backbones = ['bilstm', 'textcnn', 'transenc', 'bert', 'roberta']
    elif args.backbone:
        backbones = [args.backbone]
    else:
        print("Error: specify --backbone or --all_backbones")
        return

    all_results = {}
    compute_bs = not args.no_bertscore

    for bb in backbones:
        print(f"\n{'='*60}")
        print(f"Running attacks on: {bb}")
        print(f"{'='*60}")

        # Find checkpoint
        ckpt = args.checkpoint
        if ckpt is None:
            # Auto-detect from results directory
            auto_ckpt = f"results/checkpoints/fiqa/{bb}/best_model.pt"
            if os.path.exists(auto_ckpt):
                ckpt = auto_ckpt

        try:
            results = run_attacks_for_backbone(bb, config, device, ckpt, compute_bs)
            all_results[bb] = results
        except Exception as e:
            print(f"  ERROR on {bb}: {e}")
            import traceback
            traceback.print_exc()
            all_results[bb] = {'error': str(e)}

    # Save results
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print("Attack Results Summary")
    print(f"{'='*60}")
    print(f"\n{'Method':<15} {'BLEU↓':>8} {'BERTScore↓':>12} {'PII Rec.↓':>10}")
    print("-" * 50)

    for bb, res in all_results.items():
        if 'error' in res:
            print(f"{bb:<15} {'ERROR':>8}")
            continue
        nnd = res.get('nnd', {})
        ima = res.get('ima', {})
        print(f"  NND-{bb:<9} {nnd.get('bleu', '-'):>8} {nnd.get('bertscore', '-'):>12} {nnd.get('pii_recovery', '-'):>9}%")
        print(f"  IMA-{bb:<9} {ima.get('bleu', '-'):>8} {ima.get('bertscore', '-'):>12} {ima.get('pii_recovery', '-'):>9}%")

    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
