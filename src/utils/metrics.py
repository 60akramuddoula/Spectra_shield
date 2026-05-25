"""
SpectraShield — Metrics

Provides evaluation metrics matching PeriNet's benchmarking:
  - Classification accuracy (Table 2 — CIFAR-10)
  - Macro F1-score (Table 4 — FiQA)
  - Throughput measurement in samples/sec (Table 7)

Author: SpectraShield Team (ICDM 2026)
"""

import time
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from typing import List, Tuple, Optional, Dict


def compute_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """
    Compute classification accuracy.

    Matches PeriNet Table 2 metric.

    Args:
        predictions: model logits or probabilities, shape (N, C)
        targets: ground truth labels, shape (N,)

    Returns:
        accuracy as a percentage (0-100)
    """
    pred_labels = predictions.argmax(dim=-1)
    correct = (pred_labels == targets).sum().item()
    total = targets.size(0)
    return 100.0 * correct / total


def compute_f1_macro(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """
    Compute macro-averaged F1-score.

    Matches PeriNet Table 4 metric for FiQA sentiment analysis.

    Args:
        predictions: model logits, shape (N, C)
        targets: ground truth labels, shape (N,)

    Returns:
        macro F1-score as a percentage (0-100)
    """
    pred_labels = predictions.argmax(dim=-1).cpu().numpy()
    true_labels = targets.cpu().numpy()
    f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    return 100.0 * f1


@torch.no_grad()
def measure_throughput(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    warmup_batches: int = 10,
    measure_batches: int = 50,
    obfuscator: Optional[nn.Module] = None,
) -> float:
    """
    Measure throughput in samples per second.

    Matches PeriNet Table 7 metric (sentences/sec for text, images/sec for images).
    Includes obfuscation time in the measurement for fair comparison.

    Args:
        model: the backbone model
        dataloader: data loader with the test set
        device: computation device (CPU/CUDA)
        warmup_batches: number of batches to skip for GPU warm-up
        measure_batches: number of batches to time
        obfuscator: optional FPO module to include in timing

    Returns:
        throughput in samples per second
    """
    model.eval()
    if obfuscator is not None:
        obfuscator.eval()

    # Warm-up phase
    batch_iter = iter(dataloader)
    for i in range(warmup_batches):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(dataloader)
            batch = next(batch_iter)

        if isinstance(batch, (list, tuple)):
            inputs = batch[0].to(device)
        else:
            inputs = batch['input_ids'].to(device) if isinstance(batch, dict) else batch.to(device)

        if obfuscator is not None:
            inputs = obfuscator(inputs)
        _ = model(inputs)

    # Synchronize GPU before measurement
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measurement phase
    total_samples = 0
    start_time = time.time()

    for i in range(measure_batches):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(dataloader)
            batch = next(batch_iter)

        if isinstance(batch, (list, tuple)):
            inputs = batch[0].to(device)
        else:
            inputs = batch['input_ids'].to(device) if isinstance(batch, dict) else batch.to(device)

        batch_size = inputs.size(0)

        if obfuscator is not None:
            inputs = obfuscator(inputs)
        _ = model(inputs)

        total_samples += batch_size

    # Synchronize GPU after measurement
    if device.type == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.time() - start_time
    throughput = total_samples / elapsed

    return throughput


class MetricsTracker:
    """
    Tracks training metrics across epochs.

    Provides running averages for loss, accuracy/F1, and learning rate.
    """

    def __init__(self):
        self.history: Dict[str, List[float]] = {}

    def update(self, metrics: Dict[str, float]):
        """Add a set of metrics for the current step/epoch."""
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)

    def get_latest(self, key: str) -> Optional[float]:
        """Get the most recent value for a metric."""
        if key in self.history and len(self.history[key]) > 0:
            return self.history[key][-1]
        return None

    def get_best(self, key: str, mode: str = 'max') -> Optional[float]:
        """Get the best value for a metric."""
        if key in self.history and len(self.history[key]) > 0:
            if mode == 'max':
                return max(self.history[key])
            else:
                return min(self.history[key])
        return None

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for all tracked metrics."""
        result = {}
        for key, values in self.history.items():
            result[key] = {
                'last': values[-1],
                'best': max(values),
                'mean': np.mean(values),
            }
        return result
