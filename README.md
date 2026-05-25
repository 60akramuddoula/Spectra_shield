# SpectraShield: Frequency-Partitioned Adaptive Privacy Shielding for Modality-Agnostic Deep Learning

> **Target venue**: IEEE ICDM 2026 | **Baseline**: PeriNet (WWW '26)

## Overview

SpectraShield is a novel privacy-preserving deep learning framework that addresses the fundamental limitations of PeriNet's uniform periodic transformations. Instead of applying a single global period across all features, SpectraShield **decomposes inputs in the frequency domain** and **learns** which frequency bands are privacy-sensitive vs. task-relevant, applying targeted obfuscation only where needed.

### Key Innovations

| Component | Description | Replaces (PeriNet) |
|-----------|-------------|-------------------|
| **Frequency-Partitioned Obfuscation (FPO)** | Learnable frequency mask for selective obfuscation | Gaussian Periodic Obfuscation (fixed T) |
| **Harmonic Gating Activation (HGA)** | Smooth, per-channel learnable periodic gating | SinLU (hard rectification) |
| **Frequency Alignment Loss (FAL)** | Single-sample consistency loss | Period-aware Contrastive Learning (2 samples) |

### Advantages over PeriNet

- **More accurate**: Preserves task-relevant frequency components by design
- **More efficient**: Single-sample loss (no contrastive pairs = half compute)
- **More interpretable**: Learned mask directly visualizes privacy partitioning
- **Simpler training**: End-to-end (no two-stage warm-up + quantization)
- **Fewer hyperparameters**: 3 (λ, μ, σ) vs. PeriNet's 5+ (T, λ₁, λ₂, β, E_warm)

---

## Project Structure

```
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── configs/
│   ├── cifar10.yaml                    # CIFAR-10 experiment config
│   └── fiqa.yaml                       # FiQA experiment config
├── src/
│   ├── obfuscation/
│   │   ├── image_fpo.py                # FPO for images (DCT-based)
│   │   └── text_fpo.py                 # FPO for text (Cayley orthogonal)
│   ├── activations/
│   │   └── hga.py                      # Harmonic Gating Activation
│   ├── losses/
│   │   └── frequency_alignment.py      # FAL + mask sparsity loss
│   ├── models/
│   │   ├── image_backbones.py          # AlexNet, VGG-16, ResNet-18, DenseNet-121, ViT
│   │   └── text_backbones.py           # BiLSTM, Text-CNN, TransEnc, BERT, RoBERTa
│   ├── datasets/
│   │   ├── cifar10.py                  # CIFAR-10 loader
│   │   └── fiqa.py                     # FiQA loader
│   └── utils/
│       ├── spectral_utils.py           # DCT/IDCT, Cayley parametrization
│       ├── metrics.py                  # Accuracy, F1, throughput
│       └── training.py                 # Unified training loop
├── train_image.py                      # CIFAR-10 training entry point
├── train_text.py                       # FiQA training entry point
├── evaluate.py                         # Evaluation from checkpoints
├── measure_throughput.py               # Throughput benchmarking
├── generate_tables.py                  # LaTeX table generation
└── scripts/
    ├── run_all_cifar10.ps1             # Run all CIFAR-10 experiments
    ├── run_all_fiqa.ps1                # Run all FiQA experiments
    └── clean.ps1                       # Clean results
```

---

## Quick Start

### 1. Install Dependencies

```powershell
# Create virtual environment (recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

**Required**: Python ≥ 3.9, PyTorch ≥ 2.0, CUDA (recommended for GPU training)

### 2. Train a Single Model

```powershell
# CIFAR-10 with ResNet-18
python train_image.py --backbone resnet18

# FiQA with BERT
python train_text.py --backbone bert

# With custom device
python train_image.py --backbone vgg16 --device cuda:0

# Override hyperparameters
python train_image.py --backbone resnet18 --epochs 50 --lr 0.0005
```

### 3. Run All Experiments

```powershell
# All CIFAR-10 backbones (AlexNet, VGG-16, ResNet-18, DenseNet-121, ViT)
.\scripts\run_all_cifar10.ps1

# All FiQA backbones (BiLSTM, Text-CNN, TransEnc, BERT, RoBERTa) + throughput
.\scripts\run_all_fiqa.ps1
```

### 4. Evaluate from Checkpoint

```powershell
python evaluate.py --checkpoint results/checkpoints/cifar10/resnet18/best_model.pt --modality image
python evaluate.py --checkpoint results/checkpoints/fiqa/bert/best_model.pt --modality text

# With mask visualization (saves interpretability figure)
python evaluate.py --checkpoint results/checkpoints/cifar10/resnet18/best_model.pt --modality image --visualize_mask
```

### 5. Measure Throughput

```powershell
# Single model
python measure_throughput.py --backbone bert

# All text models
python measure_throughput.py --all
```

### 6. Generate Paper Tables

```powershell
python generate_tables.py
```

This reads results from `results/` and generates LaTeX tables in `results/tables/`:
- `table_cifar10.tex` — CIFAR-10 accuracy comparison (matches PeriNet Table 2)
- `table_throughput.tex` — Text throughput comparison (matches PeriNet Table 7)
- `table_fiqa.tex` — FiQA F1-score comparison (matches PeriNet Table 4)

### 7. Clean Results

```powershell
.\scripts\clean.ps1
```

---

## Experimental Settings

### Settings from PeriNet Paper (Directly Used)

| Setting | Value | Source |
|---------|-------|--------|
| GPU | NVIDIA GeForce RTX 3090 | Paper §5.1 |
| Framework | PyTorch | Paper §5.1 |
| Image architectures | AlexNet, VGG, ResNet, DenseNet, ViT | Table 2 |
| Text architectures | BiLSTM, Text-CNN, TransEnc, BERT, RoBERTa | Table 4 |
| BERT/RoBERTa | Pre-trained on Wikipedia + BookCorpus | §5.1 |
| CIFAR-10 metric | Classification accuracy (%) | Table 2 |
| FiQA metric | F1-score (macro) | Table 4 |
| Throughput metric | Sentences per second | Table 7 |

### Assumed Settings (Not in Paper)

> ⚠️ The following settings are **not disclosed** in the PeriNet paper.
> We use standard settings and document them clearly.

| Setting | Assumed Value | Justification |
|---------|--------------|---------------|
| VGG variant | VGG-16 | Most common in literature |
| ResNet variant | ResNet-18 | Standard for CIFAR-10 (32×32) |
| DenseNet variant | DenseNet-121 | Most common variant |
| ViT config | patch=4, dim=256, 6 layers | Adapted for 32×32 input |
| Image batch size | 128 | Standard for CIFAR-10 |
| Image LR | 0.001 (Adam) | Standard classification LR |
| Image epochs | 100 | Standard for convergence |
| Text batch size | 32 | Standard for NLP |
| BERT/RoBERTa LR | 2e-5 (AdamW) | Standard fine-tuning LR |
| BiLSTM hidden dim | 256 | Standard for sentiment analysis |
| TextCNN filters | [3,4,5] × 100 | Kim (2014) |
| Max sequence length | 128 | Standard for short text |
| FiQA discretization | ≥0.3 positive, ≤-0.3 negative | Reasonable symmetric thresholds |

### SpectraShield Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| σ (noise_scale) | 0.1 | Gaussian noise standard deviation |
| α (noise_amplification) | 1.0 | Noise multiplier on masked components |
| λ (fal_weight) | 0.1 | Frequency Alignment Loss weight |
| μ (mask_sparsity_weight) | 0.01 | Mask sparsity regularization weight |
| HGA α₀ | 1.0 | Initial frequency for HGA |
| HGA β₀ | 0.0 | Initial phase for HGA |

---

## Comparison with PeriNet

We compare against PeriNet's **reported numbers** from the published paper. No re-implementation of PeriNet is needed — their results are hardcoded in `generate_tables.py` for fair comparison.

### Tables Produced

| Our Table | Matches PeriNet | Content |
|-----------|----------------|---------|
| Table 1 | Table 2 (CIFAR-10 cols) | Image classification accuracy |
| Table 2 | Table 7 | Text throughput (sentences/sec) |
| Table 3 | Table 4 (FiQA cols) | Sentiment analysis F1-score |

---

## Technical Details

### Frequency-Partitioned Obfuscation (FPO)

**Image mode**: Uses 2D Discrete Cosine Transform (DCT) to decompose images into frequency components. A learnable mask sigmoid(θ) ∈ [0,1]^(H×W) partitions these into preserved (task-critical) and obfuscated (privacy-critical) components.

**Text mode**: Uses a learnable orthogonal transform (Cayley parametrization) to decompose text embeddings into spectral components, then applies the same selective obfuscation.

### Harmonic Gating Activation (HGA)

```
HGA(x) = x · (0.5 + 0.5 · sin(α·x + β))
```

- `α` and `β` are learnable per-channel
- Smooth everywhere (no hard rectification like SinLU)
- The gate oscillates between 0 and 1, providing periodic modulation
- The linear factor `x` preserves input magnitude

### Frequency Alignment Loss (FAL)

```
ℒ_total = ℒ_task + λ · ℒ_FAL + μ · ℒ_mask
ℒ_FAL = || Φ(X') - Φ(X) ||²_F       (feature alignment)
ℒ_mask = mean(sigmoid(θ))             (mask sparsity)
```

Single-sample loss — no contrastive pairs needed.

---

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size with `--batch_size 64`
2. **FiQA dataset not available**: The code falls back to synthetic data for testing. For real experiments, ensure `datasets` library can access HuggingFace.
3. **Slow training on CPU**: Use `--device cuda:0` if GPU available. BERT/RoBERTa training on CPU is very slow.
4. **Import errors**: Ensure you run from the project root directory.

### VS Code Setup

This project is designed for VS Code. Recommended settings:

1. Open `c:\Novel research` as workspace
2. Select the Python interpreter from your virtual environment
3. Use the integrated terminal to run scripts
4. Install the Python extension for IntelliSense

---

## Citation

If you use SpectraShield in your research, please cite:

```bibtex
@inproceedings{spectrashield2026,
  title={SpectraShield: Frequency-Partitioned Adaptive Privacy Shielding for Modality-Agnostic Deep Learning},
  author={[Authors]},
  booktitle={Proceedings of the IEEE International Conference on Data Mining (ICDM)},
  year={2026}
}
```

## License

This project is for research purposes. Please see LICENSE for details.
