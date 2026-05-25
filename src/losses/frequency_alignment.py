"""
SpectraShield — Frequency Alignment Loss (FAL)

Novel Component #3: Training regularization.

    ℒ_total = ℒ_task + λ · ℒ_FAL + μ · ℒ_mask

Where:
    ℒ_FAL = || Φ(X') - Φ(X) ||²_F    — Feature alignment after obfuscation
    ℒ_mask = || M ||₁                  — Mask sparsity (encourages more privacy)

This is a SINGLE-SAMPLE consistency loss — no contrastive pairs needed.

Advantages over PeriNet's Period-aware Contrastive Learning:
  - Half the compute (single sample vs. two obfuscated versions)
  - More stable (direct alignment vs. cosine similarity optimization)
  - Explicit privacy control via mask sparsity weight μ
  - Only 2 hyperparameters (λ, μ) vs. PeriNet's 3 (λ₁, λ₂, β)

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict


class FrequencyAlignmentLoss(nn.Module):
    """
    Frequency Alignment Loss (FAL) with mask sparsity regularization.

    Ensures that the backbone model produces similar features for clean
    and obfuscated inputs, while the mask sparsity term encourages
    maximum obfuscation (minimum preservation).

    The tension between ℒ_task (needs preserved features) and ℒ_mask
    (wants to obfuscate everything) drives the mask to find the optimal
    privacy-utility partition.

    Args:
        fal_weight: λ — weight for feature alignment loss
        mask_sparsity_weight: μ — weight for mask L1 sparsity
    """

    def __init__(
        self,
        fal_weight: float = 0.1,
        mask_sparsity_weight: float = 0.01,
    ):
        super().__init__()
        self.fal_weight = fal_weight
        self.mask_sparsity_weight = mask_sparsity_weight

    def compute_fal(
        self,
        features_obfuscated: torch.Tensor,
        features_clean: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the Frequency Alignment Loss.

        Measures how much the obfuscation distorts the backbone's features.
        Lower = better alignment (obfuscation doesn't hurt task features).

        Args:
            features_obfuscated: backbone features from obfuscated input, shape (B, D)
            features_clean: backbone features from clean input, shape (B, D)

        Returns:
            ℒ_FAL scalar
        """
        # Frobenius norm of feature difference, averaged over batch
        diff = features_obfuscated - features_clean
        loss = torch.mean(torch.sum(diff ** 2, dim=-1))
        return loss

    def compute_mask_sparsity(
        self,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute mask sparsity loss (L1 norm).

        Encourages the mask to be sparse (more zeros = more obfuscation = more privacy).

        Args:
            mask: the frequency mask after sigmoid, shape (1, 1, ..., D)

        Returns:
            ℒ_mask scalar
        """
        return mask.mean()  # Mean of sigmoid values; lower = more sparse

    def forward(
        self,
        features_obfuscated: torch.Tensor,
        features_clean: torch.Tensor,
        mask: torch.Tensor,
        task_loss: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the total SpectraShield loss.

        ℒ_total = ℒ_task + λ · ℒ_FAL + μ · ℒ_mask

        Args:
            features_obfuscated: backbone features from obfuscated input
            features_clean: backbone features from clean input
            mask: the learned frequency mask (after sigmoid)
            task_loss: ℒ_task (e.g., cross-entropy)

        Returns:
            total_loss: the combined loss scalar
            loss_dict: dictionary with individual loss components for logging
        """
        fal_loss = self.compute_fal(features_obfuscated, features_clean)
        mask_loss = self.compute_mask_sparsity(mask)

        total_loss = task_loss + self.fal_weight * fal_loss + self.mask_sparsity_weight * mask_loss

        loss_dict = {
            'task_loss': task_loss.item(),
            'fal_loss': fal_loss.item(),
            'mask_loss': mask_loss.item(),
            'total_loss': total_loss.item(),
            'mask_sparsity': 1.0 - mask.mean().item(),
        }

        return total_loss, loss_dict

    def extra_repr(self) -> str:
        return f'fal_weight={self.fal_weight}, mask_sparsity_weight={self.mask_sparsity_weight}'
