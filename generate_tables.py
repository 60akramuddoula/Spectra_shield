"""
SpectraShield — Table Generation Script

Generates LaTeX tables for the paper, matching PeriNet's table format.
Includes PeriNet's reported numbers for head-to-head comparison.

Usage:
    python generate_tables.py
    python generate_tables.py --results_dir results/

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import json
import argparse
from typing import Dict, Optional

# PeriNet reported numbers from the paper (manually extracted from Table 2, 3, 4, 5, 6, 7)
# These are used for comparison — we do NOT re-implement PeriNet.

# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 1 — Classification Accuracy (%) across 5 datasets (PeriNet Table 2)
# Datasets: LFW ↑, MNIST ↑, AT&T ↑, CIFAR-10 ↑, MedMNIST ↑
# Models:   AlexNet, VGG-16, ResNet-18, DenseNet-121, ViT
# ═══════════════════════════════════════════════════════════════════════════════

DATASETS_ORDER = ['lfw', 'mnist', 'att', 'cifar10', 'medmnist']
DATASETS_DISPLAY = {
    'lfw': 'LFW $\\uparrow$',
    'mnist': 'MNIST $\\uparrow$',
    'att': 'AT\\&T $\\uparrow$',
    'cifar10': 'CIFAR-10 $\\uparrow$',
    'medmnist': 'MedMNIST $\\uparrow$',
}
MODELS_ORDER = ['alexnet', 'vgg16', 'resnet18', 'densenet121', 'vit']
MODELS_DISPLAY = {'alexnet': 'AlexNet', 'vgg16': 'VGG', 'resnet18': 'ResNet', 'densenet121': 'DenseNet', 'vit': 'ViT'}

# Numbers extracted from PeriNet paper Table 2 (classification accuracy %)
# Format: {method: {dataset: {model: value}}}
PERINET_MULTI_DATASET = {
    'Baseline (No Defense)': {
        'lfw':      {'alexnet': 70.23, 'vgg16': 90.31, 'resnet18': 94.25, 'densenet121': 84.21, 'vit': 94.59},
        'mnist':    {'alexnet': 96.28, 'vgg16': 99.51, 'resnet18': 99.27, 'densenet121': 98.73, 'vit': 99.87},
        'att':      {'alexnet': 80.23, 'vgg16': 99.79, 'resnet18': 99.01, 'densenet121': 99.87, 'vit': 99.87},
        'cifar10':  {'alexnet': 78.15, 'vgg16': 92.64, 'resnet18': 95.28, 'densenet121': 88.35, 'vit': 98.17},
        'medmnist': {'alexnet': 92.21, 'vgg16': 94.85, 'resnet18': 91.27, 'densenet121': 96.02, 'vit': 96.02},
    },
    'Disguised-Nets [36]': {
        'lfw':      {'alexnet': 66.18, 'vgg16': 85.27, 'resnet18': 86.37, 'densenet121': 78.85, 'vit': 90.26},
        'mnist':    {'alexnet': 84.44, 'vgg16': 97.51, 'resnet18': 97.23, 'densenet121': 96.26, 'vit': 97.57},
        'att':      {'alexnet': 78.91, 'vgg16': 98.51, 'resnet18': 98.26, 'densenet121': 98.53, 'vit': 98.26},
        'cifar10':  {'alexnet': 74.18, 'vgg16': 89.51, 'resnet18': 84.56, 'densenet121': 84.96, 'vit': 92.13},
        'medmnist': {'alexnet': 88.47, 'vgg16': 90.65, 'resnet18': 85.67, 'densenet121': 93.41, 'vit': 92.13},
    },
    'Bit-Planes [12]': {
        'lfw':      {'alexnet': 60.26, 'vgg16': 83.31, 'resnet18': 81.64, 'densenet121': 76.57, 'vit': 86.99},
        'mnist':    {'alexnet': 80.18, 'vgg16': 95.64, 'resnet18': 93.51, 'densenet121': 93.63, 'vit': 96.23},
        'att':      {'alexnet': 74.93, 'vgg16': 95.63, 'resnet18': 95.72, 'densenet121': 94.87, 'vit': 96.23},
        'cifar10':  {'alexnet': 74.18, 'vgg16': 84.98, 'resnet18': 84.56, 'densenet121': 92.96, 'vit': 85.46},
        'medmnist': {'alexnet': 77.54, 'vgg16': 85.53, 'resnet18': 84.65, 'densenet121': 90.87, 'vit': 90.87},
    },
    'CODER [38]': {
        'lfw':      {'alexnet': 52.23, 'vgg16': 70.23, 'resnet18': 70.35, 'densenet121': 64.73, 'vit': 72.17},
        'mnist':    {'alexnet': 67.87, 'vgg16': 94.81, 'resnet18': 91.36, 'densenet121': 83.02, 'vit': 89.57},
        'att':      {'alexnet': 67.43, 'vgg16': 78.51, 'resnet18': 76.36, 'densenet121': 84.57, 'vit': 89.67},
        'cifar10':  {'alexnet': 60.18, 'vgg16': 80.67, 'resnet18': 74.19, 'densenet121': 84.53, 'vit': 85.46},
        'medmnist': {'alexnet': 74.19, 'vgg16': 79.87, 'resnet18': 75.57, 'densenet121': 84.53, 'vit': 85.46},
    },
    'Block-DP [18]': {
        'lfw':      {'alexnet': 57.41, 'vgg16': 76.28, 'resnet18': 76.36, 'densenet121': 68.32, 'vit': 73.81},
        'mnist':    {'alexnet': 74.62, 'vgg16': 93.85, 'resnet18': 83.02, 'densenet121': 83.57, 'vit': 94.87},
        'att':      {'alexnet': 65.31, 'vgg16': 84.23, 'resnet18': 84.28, 'densenet121': 84.57, 'vit': 89.67},
        'cifar10':  {'alexnet': 67.48, 'vgg16': 88.35, 'resnet18': 83.02, 'densenet121': 83.57, 'vit': 91.67},
        'medmnist': {'alexnet': 77.81, 'vgg16': 82.35, 'resnet18': 78.18, 'densenet121': 87.45, 'vit': 87.65},
    },
    'VIM [21]': {
        'lfw':      {'alexnet': 60.51, 'vgg16': 81.28, 'resnet18': 83.51, 'densenet121': 69.01, 'vit': 81.87},
        'mnist':    {'alexnet': 85.92, 'vgg16': 98.12, 'resnet18': 96.81, 'densenet121': 98.03, 'vit': 99.14},
        'att':      {'alexnet': 71.21, 'vgg16': 91.57, 'resnet18': 87.41, 'densenet121': 94.57, 'vit': 94.14},
        'cifar10':  {'alexnet': 73.51, 'vgg16': 90.28, 'resnet18': 91.54, 'densenet121': 91.23, 'vit': 95.15},
        'medmnist': {'alexnet': 80.57, 'vgg16': 87.92, 'resnet18': 84.76, 'densenet121': 86.23, 'vit': 91.11},
    },
    'PeriNet': {
        'lfw':      {'alexnet': 68.32, 'vgg16': 88.36, 'resnet18': 92.73, 'densenet121': 81.58, 'vit': 91.57},
        'mnist':    {'alexnet': 86.05, 'vgg16': 99.34, 'resnet18': 99.02, 'densenet121': 98.72, 'vit': 99.08},
        'att':      {'alexnet': 79.54, 'vgg16': 99.01, 'resnet18': 99.14, 'densenet121': 98.85, 'vit': 99.63},
        'cifar10':  {'alexnet': 75.32, 'vgg16': 91.32, 'resnet18': 93.73, 'densenet121': 86.54, 'vit': 96.54},
        'medmnist': {'alexnet': 91.87, 'vgg16': 93.61, 'resnet18': 90.12, 'densenet121': 95.01, 'vit': 95.01},
    },
}

# ───────────── TABLE 2 — Text Throughput (PeriNet Table 7) ─────────────
PERINET_TEXT_THROUGHPUT = {
    'Baseline (No Defense)': {'bilstm': 4821.3, 'textcnn': 5210.6, 'transenc': 4387.2, 'bert': 1250.4, 'roberta': 1189.5},
    'Ew-tune [2]':           {'bilstm': 3112.8, 'textcnn': 3520.5, 'transenc': 2947.3, 'bert': 720.2, 'roberta': 683.7},
    '1-Diffractor [28]':     {'bilstm': 3921.4, 'textcnn': 4102.8, 'transenc': 3679.7, 'bert': 980.5, 'roberta': 935.6},
    'EP [7]':                {'bilstm': 4052.7, 'textcnn': 4289.4, 'transenc': 3802.5, 'bert': 1100.7, 'roberta': 979.1},
    'PeriNet':               {'bilstm': 4685.6, 'textcnn': 4982.1, 'transenc': 4233.9, 'bert': 1200.8, 'roberta': 1148.2},
}

# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 3 — Task Performance across 3 text datasets (PeriNet Table 4)
# Datasets: FiQA (F1-score) ↑, FinNER (F1-score) ↑, AG News (Accuracy) ↑
# Models:   BiLSTM, Text-CNN, TransEnc, BERT, RoBERTa
# ═══════════════════════════════════════════════════════════════════════════════

TEXT_DATASETS_ORDER = ['fiqa', 'finner', 'agnews']
TEXT_DATASETS_DISPLAY = {
    'fiqa': 'FiQA (F1-score) $\\uparrow$',
    'finner': 'FinNER (F1-score) $\\uparrow$',
    'agnews': 'AG News (Accuracy) $\\uparrow$',
}
TEXT_MODELS_ORDER = ['bilstm', 'textcnn', 'transenc', 'bert', 'roberta']
TEXT_MODELS_DISPLAY = {
    'bilstm': 'BiLSTM', 'textcnn': 'Text-CNN', 'transenc': 'TransEnc',
    'bert': 'BERT', 'roberta': 'RoBERTa',
}

# Numbers extracted from PeriNet paper Table 4
PERINET_TEXT_TASKS = {
    'Baseline (No Defense)': {
        'fiqa':    {'bilstm': 75.5, 'textcnn': 76.5, 'transenc': 78.0, 'bert': 78.2, 'roberta': 80.6},
        'finner':  {'bilstm': 79.2, 'textcnn': 81.3, 'transenc': 82.5, 'bert': 83.4, 'roberta': 84.6},
        'agnews':  {'bilstm': 90.8, 'textcnn': 92.1, 'transenc': 93.5, 'bert': 94.8, 'roberta': 95.2},
    },
    'EW-tune ($\\epsilon=1$) [2]': {
        'fiqa':    {'bilstm': 66.3, 'textcnn': 69.5, 'transenc': 70.8, 'bert': 70.3, 'roberta': 71.2},
        'finner':  {'bilstm': 70.1, 'textcnn': 71.4, 'transenc': 72.8, 'bert': 74.2, 'roberta': 75.2},
        'agnews':  {'bilstm': 83.2, 'textcnn': 84.7, 'transenc': 86.4, 'bert': 88.2, 'roberta': 89.0},
    },
    '1-Diffractor (15\\%) [28]': {
        'fiqa':    {'bilstm': 69.5, 'textcnn': 71.1, 'transenc': 72.6, 'bert': 72.5, 'roberta': 73.8},
        'finner':  {'bilstm': 69.3, 'textcnn': 70.8, 'transenc': 71.4, 'bert': 71.8, 'roberta': 72.2},
        'agnews':  {'bilstm': 84.0, 'textcnn': 85.2, 'transenc': 87.5, 'bert': 89.5, 'roberta': 90.1},
    },
    'EP ($\\sigma=0.1$) [7]': {
        'fiqa':    {'bilstm': 69.2, 'textcnn': 74.0, 'transenc': 75.1, 'bert': 74.9, 'roberta': 75.3},
        'finner':  {'bilstm': 73.2, 'textcnn': 74.1, 'transenc': 75.6, 'bert': 77.9, 'roberta': 78.5},
        'agnews':  {'bilstm': 86.1, 'textcnn': 87.3, 'transenc': 88.8, 'bert': 91.3, 'roberta': 91.7},
    },
    'PeriNet': {
        'fiqa':    {'bilstm': 74.2, 'textcnn': 75.8, 'transenc': 77.1, 'bert': 77.6, 'roberta': 79.4},
        'finner':  {'bilstm': 78.2, 'textcnn': 79.7, 'transenc': 80.9, 'bert': 82.1, 'roberta': 83.0},
        'agnews':  {'bilstm': 89.7, 'textcnn': 91.0, 'transenc': 92.2, 'bert': 93.7, 'roberta': 94.1},
    },
}

# ───────────── TABLE 4 — Image Throughput (PeriNet Table 3) ─────────────
PERINET_IMAGE_THROUGHPUT = {
    'Baseline (No Defense)': {'alexnet': 7636.8, 'vgg16': 421.4, 'resnet18': 632.2, 'densenet121': 565.2, 'vit': 325.2},
    'Disguised-Nets [36]':  {'alexnet': 7223.2, 'vgg16': 405.3, 'resnet18': 595.7, 'densenet121': 527.1, 'vit': 307.2},
    'Bit-Planes [12]':      {'alexnet': 7133.8, 'vgg16': 397.2, 'resnet18': 586.5, 'densenet121': 519.8, 'vit': 299.6},
    'CODER [38]':           {'alexnet': 7338.7, 'vgg16': 410.7, 'resnet18': 612.1, 'densenet121': 543.1, 'vit': 304.1},
    'Block-DP [18]':        {'alexnet': 6841.5, 'vgg16': 403.2, 'resnet18': 596.7, 'densenet121': 519.2, 'vit': 314.4},
    'VIM [21]':             {'alexnet': 6810.1, 'vgg16': 401.9, 'resnet18': 582.2, 'densenet121': 520.4, 'vit': 316.5},
    'PeriNet':              {'alexnet': 7501.1, 'vgg16': 419.1, 'resnet18': 621.8, 'densenet121': 556.5, 'vit': 320.8},
}

# ───────────── TABLE 5 — NND Attack (PeriNet Table 5) ─────────────
# Metrics: BLEU ↓, BERTScore ↓, PII Recovery (%) ↓
# Lower is better (more privacy)
PERINET_NND_ATTACK = {
    'Baseline (No Defense)': {'bleu': 48.7, 'bertscore': 0.82, 'pii_recovery': 69.5},
    'EW-tune ($\\epsilon=1$) [2]':       {'bleu': 36.8, 'bertscore': 0.72, 'pii_recovery': 40.3},
    '1-Diffractor (15\\%) [28]':  {'bleu': 33.4, 'bertscore': 0.69, 'pii_recovery': 35.1},
    'EP ($\\sigma=0.1$) [7]':     {'bleu': 28.1, 'bertscore': 0.63, 'pii_recovery': 27.5},
    'PeriNet':              {'bleu': 20.3, 'bertscore': 0.45, 'pii_recovery': 11.2},
}

# ───────────── TABLE 6 — IMA Attack (PeriNet Table 6) ─────────────
PERINET_IMA_ATTACK = {
    'Baseline (No Defense)': {'bleu': 52.8, 'bertscore': 0.87, 'pii_recovery': 74.2},
    'EW-tune ($\\epsilon=1$) [2]':       {'bleu': 38.6, 'bertscore': 0.74, 'pii_recovery': 41.5},
    '1-Diffractor (15\\%) [28]':  {'bleu': 34.2, 'bertscore': 0.71, 'pii_recovery': 36.8},
    'EP ($\\sigma=0.1$) [7]':     {'bleu': 29.5, 'bertscore': 0.65, 'pii_recovery': 28.7},
    'PeriNet':              {'bleu': 17.9, 'bertscore': 0.42, 'pii_recovery': 9.6},
}


def load_our_results(results_dir: str) -> Dict:
    """Load SpectraShield results from saved JSON files."""
    results = {
        'datasets': {},  # {dataset_name: {backbone: accuracy}}
        'fiqa': {},
        'text_throughput': {}, 'image_throughput': {},
        'nnd_attack': {}, 'ima_attack': {},
    }

    # Load results for all 5 image datasets
    for ds_name in DATASETS_ORDER:
        ds_dir = os.path.join(results_dir, 'checkpoints', ds_name)
        if os.path.exists(ds_dir):
            ds_results = {}
            for backbone in os.listdir(ds_dir):
                results_file = os.path.join(ds_dir, backbone, 'results.json')
                if os.path.exists(results_file):
                    with open(results_file) as f:
                        data = json.load(f)
                    ds_results[backbone] = data.get('best_metric', None)
            results['datasets'][ds_name] = ds_results

    # FiQA results
    fiqa_dir = os.path.join(results_dir, 'checkpoints', 'fiqa')
    if os.path.exists(fiqa_dir):
        for backbone in os.listdir(fiqa_dir):
            results_file = os.path.join(fiqa_dir, backbone, 'results.json')
            if os.path.exists(results_file):
                with open(results_file) as f:
                    data = json.load(f)
                results['fiqa'][backbone] = data.get('best_metric', None)

    # Text throughput
    throughput_file = os.path.join(results_dir, 'throughput.json')
    if os.path.exists(throughput_file):
        with open(throughput_file) as f:
            results['text_throughput'] = json.load(f)

    # Image throughput
    img_throughput_file = os.path.join(results_dir, 'image_throughput.json')
    if os.path.exists(img_throughput_file):
        with open(img_throughput_file) as f:
            results['image_throughput'] = json.load(f)

    # Attack results
    attack_file = os.path.join(results_dir, 'attack_results.json')
    if os.path.exists(attack_file):
        with open(attack_file) as f:
            attack_data = json.load(f)
        nnd_bleu, nnd_bs, nnd_pii = [], [], []
        ima_bleu, ima_bs, ima_pii = [], [], []
        for bb, res in attack_data.items():
            if 'error' in res:
                continue
            nnd = res.get('nnd', {})
            ima = res.get('ima', {})
            if nnd.get('bleu') is not None:
                nnd_bleu.append(nnd['bleu'])
                nnd_bs.append(nnd.get('bertscore', 0))
                nnd_pii.append(nnd.get('pii_recovery', 0))
            if ima.get('bleu') is not None:
                ima_bleu.append(ima['bleu'])
                ima_bs.append(ima.get('bertscore', 0))
                ima_pii.append(ima.get('pii_recovery', 0))
        if nnd_bleu:
            results['nnd_attack'] = {
                'bleu': round(sum(nnd_bleu) / len(nnd_bleu), 1),
                'bertscore': round(sum(nnd_bs) / len(nnd_bs), 2),
                'pii_recovery': round(sum(nnd_pii) / len(nnd_pii), 1),
            }
        if ima_bleu:
            results['ima_attack'] = {
                'bleu': round(sum(ima_bleu) / len(ima_bleu), 1),
                'bertscore': round(sum(ima_bs) / len(ima_bs), 2),
                'pii_recovery': round(sum(ima_pii) / len(ima_pii), 1),
            }

    return results


def generate_multi_dataset_table(our_results: Dict, output_dir: str):
    """
    Generate Table 1: Classification accuracy (%) across 5 datasets.
    Matches PeriNet Table 2 format: wide table with dataset groups.
    """
    n_models = len(MODELS_ORDER)
    n_datasets = len(DATASETS_ORDER)
    total_cols = n_models * n_datasets

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Comparison of classification accuracy across different datasets using various obfuscation methods.}")
    lines.append(r"\label{tab:classification}")
    lines.append(r"\resizebox{\textwidth}{!}{")
    lines.append(r"\begin{tabular}{l" + "|ccccc" * n_datasets + "}")
    lines.append(r"\toprule")

    # Dataset header row (spanning 5 columns each)
    ds_headers = []
    for ds in DATASETS_ORDER:
        ds_headers.append(r"\multicolumn{5}{c}{" + DATASETS_DISPLAY[ds] + "}")
    lines.append(r"Method & " + " & ".join(ds_headers) + r" \\")

    # Model sub-header row
    model_headers = []
    for _ in DATASETS_ORDER:
        for m in MODELS_ORDER:
            model_headers.append(MODELS_DISPLAY[m])
    lines.append(r" & " + " & ".join(model_headers) + r" \\")
    lines.append(r"\midrule")

    # Data rows for each method (PeriNet baselines)
    for method_name, method_data in PERINET_MULTI_DATASET.items():
        values = []
        for ds in DATASETS_ORDER:
            ds_data = method_data.get(ds, {})
            for m in MODELS_ORDER:
                val = ds_data.get(m, '-')
                values.append(f"{val:.2f}" if isinstance(val, (int, float)) else str(val))
        lines.append(f"{method_name} & " + " & ".join(values) + r" \\")
        if method_name == 'Baseline (No Defense)':
            lines.append(r"\midrule")

    lines.append(r"\midrule")

    # Our SpectraShield results
    our_ds_results = our_results.get('datasets', {})
    values = []
    for ds in DATASETS_ORDER:
        ds_data = our_ds_results.get(ds, {})
        for m in MODELS_ORDER:
            val = ds_data.get(m, '-')
            if isinstance(val, (int, float)):
                values.append(r"\textbf{" + f"{val:.2f}" + "}")
            else:
                values.append(str(val))
    lines.append(r"\textbf{SpectraShield (Ours)} & " + " & ".join(values) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")

    table_str = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'table_classification.tex'), 'w') as f:
        f.write(table_str)

    print("Table 1 (Multi-dataset classification accuracy) generated.")
    print(table_str)
    return table_str


def generate_text_tasks_table(our_results: Dict, output_dir: str):
    """
    Generate Table 3: Task performance across 3 text datasets.
    Matches PeriNet Table 4 format: wide table with dataset groups.
    FiQA (F1-score), FinNER (F1-score), AG News (Accuracy).
    """
    n_models = len(TEXT_MODELS_ORDER)
    n_datasets = len(TEXT_DATASETS_ORDER)

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Comparison of task performance with different obfuscation methods across text datasets.}")
    lines.append(r"\label{tab:text_tasks}")
    lines.append(r"\resizebox{\textwidth}{!}{")
    lines.append(r"\begin{tabular}{l" + "|ccccc" * n_datasets + "}")
    lines.append(r"\toprule")

    # Dataset header row (spanning 5 columns each)
    ds_headers = []
    for ds in TEXT_DATASETS_ORDER:
        ds_headers.append(r"\multicolumn{5}{c}{" + TEXT_DATASETS_DISPLAY[ds] + "}")
    lines.append(r"Method & " + " & ".join(ds_headers) + r" \\")

    # Model sub-header row
    model_headers = []
    for _ in TEXT_DATASETS_ORDER:
        for m in TEXT_MODELS_ORDER:
            model_headers.append(TEXT_MODELS_DISPLAY[m])
    lines.append(r" & " + " & ".join(model_headers) + r" \\")
    lines.append(r"\midrule")

    # Data rows for each method
    for method_name, method_data in PERINET_TEXT_TASKS.items():
        values = []
        for ds in TEXT_DATASETS_ORDER:
            ds_data = method_data.get(ds, {})
            for m in TEXT_MODELS_ORDER:
                val = ds_data.get(m, '-')
                values.append(f"{val:.1f}" if isinstance(val, (int, float)) else str(val))
        lines.append(f"{method_name} & " + " & ".join(values) + r" \\")
        if method_name == 'Baseline (No Defense)':
            lines.append(r"\midrule")

    lines.append(r"\midrule")

    # Our SpectraShield results
    our_text_results = our_results.get('text_tasks', {})
    values = []
    for ds in TEXT_DATASETS_ORDER:
        ds_data = our_text_results.get(ds, {})
        for m in TEXT_MODELS_ORDER:
            val = ds_data.get(m, '-')
            if isinstance(val, (int, float)):
                values.append(r"\textbf{" + f"{val:.1f}" + "}")
            else:
                values.append(str(val))
    lines.append(r"\textbf{SpectraShield (Ours)} & " + " & ".join(values) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")

    table_str = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'table_text_tasks.tex'), 'w') as f:
        f.write(table_str)

    print("\nTable 3 (Text tasks: FiQA + FinNER + AG News) generated.")
    print(table_str)
    return table_str


def generate_text_throughput_table(our_results: Dict, output_dir: str):
    """Generate Table 2: Text throughput (sentences/sec)."""
    models = ['bilstm', 'textcnn', 'transenc', 'bert', 'roberta']
    model_display = {'bilstm': 'BiLSTM', 'textcnn': 'Text-CNN', 'transenc': 'TransEnc', 'bert': 'BERT', 'roberta': 'RoBERTa'}

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Throughput (sentences/sec) of text models with different obfuscation methods.}")
    lines.append(r"\label{tab:text_throughput}")
    lines.append(r"\resizebox{\columnwidth}{!}{")
    lines.append(r"\begin{tabular}{l" + "c" * len(models) + "}")
    lines.append(r"\toprule")
    lines.append(r"Method & " + " & ".join(model_display[m] for m in models) + r" \\")
    lines.append(r"\midrule")

    for method_name, method_data in PERINET_TEXT_THROUGHPUT.items():
        values = []
        for m in models:
            val = method_data.get(m, '-')
            values.append(f"{val:.1f}" if isinstance(val, float) else str(val))
        lines.append(f"{method_name} & " + " & ".join(values) + r" \\")
        if method_name == 'Baseline (No Defense)':
            lines.append(r"\midrule")

    lines.append(r"\midrule")

    values = []
    for m in models:
        val = our_results.get('text_throughput', {}).get(m, '-')
        if isinstance(val, (int, float)):
            values.append(r"\textbf{" + f"{val:.1f}" + "}")
        else:
            values.append(str(val))
    lines.append(r"\textbf{SpectraShield (Ours)} & " + " & ".join(values) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'table_text_throughput.tex'), 'w') as f:
        f.write(table_str)

    print("\nTable 2 (Text Throughput) generated.")
    print(table_str)
    return table_str


def generate_image_throughput_table(our_results: Dict, output_dir: str):
    """Generate Table 4: Image throughput (images/sec) — matches PeriNet Table 3."""
    architectures = ['alexnet', 'vgg16', 'resnet18', 'densenet121', 'vit']
    arch_display = {'alexnet': 'AlexNet', 'vgg16': 'VGG', 'resnet18': 'ResNet', 'densenet121': 'DenseNet', 'vit': 'ViT'}

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Comparison of throughput (images per second) across different models using various obfuscation methods.}")
    lines.append(r"\label{tab:image_throughput}")
    lines.append(r"\resizebox{\columnwidth}{!}{")
    lines.append(r"\begin{tabular}{l" + "c" * len(architectures) + "}")
    lines.append(r"\toprule")
    lines.append(r"Method & " + " & ".join(arch_display[a] for a in architectures) + r" \\")
    lines.append(r"\midrule")

    for method_name, method_data in PERINET_IMAGE_THROUGHPUT.items():
        values = []
        for arch in architectures:
            val = method_data.get(arch, '-')
            values.append(f"{val:.1f}" if isinstance(val, float) else str(val))
        lines.append(f"{method_name} & " + " & ".join(values) + r" \\")
        if method_name == 'Baseline (No Defense)':
            lines.append(r"\midrule")

    lines.append(r"\midrule")

    values = []
    for arch in architectures:
        val = our_results.get('image_throughput', {}).get(arch, '-')
        if isinstance(val, (int, float)):
            values.append(r"\textbf{" + f"{val:.1f}" + "}")
        else:
            values.append(str(val))
    lines.append(r"\textbf{SpectraShield (Ours)} & " + " & ".join(values) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'table_image_throughput.tex'), 'w') as f:
        f.write(table_str)

    print("\nTable 4 (Image Throughput) generated.")
    print(table_str)
    return table_str


def generate_nnd_attack_table(our_results: Dict, output_dir: str):
    """Generate Table 5: NND attack results — matches PeriNet Table 5."""
    metrics = ['bleu', 'bertscore', 'pii_recovery']
    metric_display = {'bleu': 'BLEU $\\downarrow$', 'bertscore': 'BERTScore $\\downarrow$', 'pii_recovery': 'PII Recovery (\\%) $\\downarrow$'}

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Model inversion attack results under Nearest-Neighbor Decoding Attack in text modality.}")
    lines.append(r"\label{tab:nnd_attack}")
    lines.append(r"\begin{tabular}{l|ccc}")
    lines.append(r"\toprule")
    lines.append(r" & \multicolumn{3}{c}{Nearest-Neighbor Decoding Attack} \\")
    lines.append(r"Method & " + " & ".join(metric_display[m] for m in metrics) + r" \\")
    lines.append(r"\midrule")

    for method_name, method_data in PERINET_NND_ATTACK.items():
        values = []
        for m in metrics:
            val = method_data.get(m, '-')
            if m == 'bertscore':
                values.append(f"{val:.2f}" if isinstance(val, float) else str(val))
            else:
                values.append(f"{val:.1f}" if isinstance(val, float) else str(val))
        lines.append(f"{method_name} & " + " & ".join(values) + r" \\")
        if method_name == 'Baseline (No Defense)':
            lines.append(r"\midrule")

    lines.append(r"\midrule")

    # Our results
    our_nnd = our_results.get('nnd_attack', {})
    values = []
    for m in metrics:
        val = our_nnd.get(m, '-')
        if isinstance(val, (int, float)):
            if m == 'bertscore':
                values.append(r"\textbf{" + f"{val:.2f}" + "}")
            else:
                values.append(r"\textbf{" + f"{val:.1f}" + "}")
        else:
            values.append(str(val))
    lines.append(r"\textbf{SpectraShield (Ours)} & " + " & ".join(values) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'table_nnd_attack.tex'), 'w') as f:
        f.write(table_str)

    print("\nTable 5 (NND Attack) generated.")
    print(table_str)
    return table_str


def generate_ima_attack_table(our_results: Dict, output_dir: str):
    """Generate Table 6: IMA attack results — matches PeriNet Table 6."""
    metrics = ['bleu', 'bertscore', 'pii_recovery']
    metric_display = {'bleu': 'BLEU $\\downarrow$', 'bertscore': 'BERTScore $\\downarrow$', 'pii_recovery': 'PII Recovery (\\%) $\\downarrow$'}

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Model inversion attack results under Inverse Mapping Model Attack in text modality.}")
    lines.append(r"\label{tab:ima_attack}")
    lines.append(r"\begin{tabular}{l|ccc}")
    lines.append(r"\toprule")
    lines.append(r" & \multicolumn{3}{c}{Inverse Mapping Model Attack} \\")
    lines.append(r"Method & " + " & ".join(metric_display[m] for m in metrics) + r" \\")
    lines.append(r"\midrule")

    for method_name, method_data in PERINET_IMA_ATTACK.items():
        values = []
        for m in metrics:
            val = method_data.get(m, '-')
            if m == 'bertscore':
                values.append(f"{val:.2f}" if isinstance(val, float) else str(val))
            else:
                values.append(f"{val:.1f}" if isinstance(val, float) else str(val))
        lines.append(f"{method_name} & " + " & ".join(values) + r" \\")
        if method_name == 'Baseline (No Defense)':
            lines.append(r"\midrule")

    lines.append(r"\midrule")

    # Our results
    our_ima = our_results.get('ima_attack', {})
    values = []
    for m in metrics:
        val = our_ima.get(m, '-')
        if isinstance(val, (int, float)):
            if m == 'bertscore':
                values.append(r"\textbf{" + f"{val:.2f}" + "}")
            else:
                values.append(r"\textbf{" + f"{val:.1f}" + "}")
        else:
            values.append(str(val))
    lines.append(r"\textbf{SpectraShield (Ours)} & " + " & ".join(values) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'table_ima_attack.tex'), 'w') as f:
        f.write(table_str)

    print("\nTable 6 (IMA Attack) generated.")
    print(table_str)
    return table_str


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Generate Tables')
    parser.add_argument('--results_dir', type=str, default='results/',
                       help='Directory containing experiment results')
    parser.add_argument('--output_dir', type=str, default='results/tables/',
                       help='Directory to save LaTeX tables')
    args = parser.parse_args()

    our_results = load_our_results(args.results_dir)

    print("=" * 60)
    print("SpectraShield — Paper Table Generation (6 Tables)")
    print("=" * 60)

    generate_multi_dataset_table(our_results, args.output_dir)          # Table 1
    generate_text_throughput_table(our_results, args.output_dir)      # Table 2
    generate_text_tasks_table(our_results, args.output_dir)            # Table 3
    generate_image_throughput_table(our_results, args.output_dir)     # Table 4
    generate_nnd_attack_table(our_results, args.output_dir)           # Table 5
    generate_ima_attack_table(our_results, args.output_dir)           # Table 6

    print(f"\nAll 6 tables saved to: {args.output_dir}")
    print("Copy the .tex files into your ICDM paper LaTeX source.")


if __name__ == '__main__':
    main()
