"""
SpectraShield — Frequency-Partitioned Obfuscation for Images (FPO)

Novel Component #1 (Image Mode): Client-side obfuscation.

Pipeline:
    1. X_freq = DCT2D(X)               — Transform to frequency domain
    2. M = sigmoid(θ_mask)              — Learnable frequency mask ∈ [0,1]^(H×W)
    3. N ~ 𝒩(0, σ²)                    — Sample Gaussian noise
    4. X'_freq = M⊙X_freq + (1-M)⊙(X_freq + α·N)   — Selective obfuscation
    5. X' = IDCT2D(X'_freq)             — Back to spatial domain

Key insight: Privacy-sensitive information (identity, fine details) is in
mid-to-high frequency components. The learnable mask M discovers this
automatically and obfuscates only the privacy-critical bands.

Advantages over PeriNet's Gaussian Periodic Obfuscation:
  - Adaptive: learns WHICH components to protect vs. preserve
  - Interpretable: mask M directly visualizes privacy/utility partitioning
  - Efficient: DCT is O(N log N), mask is a single Hadamard product

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from ..utils.spectral_utils import dct2d, idct2d


class ImageFPO(nn.Module):
    """
    Frequency-Partitioned Obfuscation for images.

    Transforms images to the DCT frequency domain, applies a learned mask
    to partition frequency components into "task-critical" (preserved) and
    "privacy-critical" (obfuscated), then transforms back.

    The mask is shared across all images in a batch (learned during training,
    fixed at inference). This matches PeriNet's approach where obfuscation
    parameters are determined during training.

    Args:
        height: image height (default: 32 for CIFAR-10)
        width: image width (default: 32 for CIFAR-10)
        channels: number of image channels (default: 3)
        noise_scale: σ — standard deviation of Gaussian noise (default: 0.1)
        noise_amplification: α — noise multiplier (default: 1.0)
        mask_init: initial value for mask logits (default: 0.0 → sigmoid=0.5)
    """

    def __init__(
        self,
        height: int = 32,
        width: int = 32,
        channels: int = 3,
        noise_scale: float = 0.1,
        noise_amplification: float = 1.0,
        mask_init: float = 0.0,
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.channels = channels
        self.noise_scale = noise_scale
        self.noise_amplification = noise_amplification

        # Learnable frequency mask logits (shared across channels and batch)
        # Shape: (1, 1, H, W) for broadcasting with (B, C, H, W) images
        self.mask_logits = nn.Parameter(
            torch.full((1, 1, height, width), mask_init)
        )

    def get_mask(self) -> torch.Tensor:
        """
        Get the current frequency mask (after sigmoid).

        Returns:
            Mask tensor of shape (1, 1, H, W) with values in [0, 1].
            Values close to 1 = preserved (task-critical).
            Values close to 0 = obfuscated (privacy-critical).
        """
        return torch.sigmoid(self.mask_logits)

    def forward(
        self,
        x: torch.Tensor,
        return_clean_features: bool = False,
    ) -> torch.Tensor:
        """
        Apply Frequency-Partitioned Obfuscation.

        Args:
            x: input images, shape (B, C, H, W)
            return_clean_features: if True, also return unobfuscated features
                                   (used for FAL loss computation during training)

        Returns:
            x_obfuscated: obfuscated images, shape (B, C, H, W)
            OR (x_obfuscated, x_clean) if return_clean_features is True
        """
        B, C, H, W = x.shape

        # Step 1: Transform to frequency domain
        x_freq = dct2d(x)  # (B, C, H, W)

        # Step 2: Get learnable mask
        mask = self.get_mask()  # (1, 1, H, W) — broadcasts over B and C

        if self.training:
            # Step 3: Generate noise (only during training)
            noise = torch.randn_like(x_freq) * self.noise_scale

            # Step 4: Selective obfuscation
            # Preserved components: M ⊙ X_freq (task-critical, high mask values)
            # Obfuscated components: (1-M) ⊙ (X_freq + α·N) (privacy-critical)
            x_freq_obf = mask * x_freq + (1 - mask) * (x_freq + self.noise_amplification * noise)
        else:
            # During inference: use deterministic noise (mean=0, so no noise effectively)
            # But we still apply the mask structure for consistency
            # This matches PeriNet's inference behavior where obfuscation is applied
            noise = torch.randn_like(x_freq) * self.noise_scale
            x_freq_obf = mask * x_freq + (1 - mask) * (x_freq + self.noise_amplification * noise)

        # Step 5: Transform back to spatial domain
        x_obfuscated = idct2d(x_freq_obf)  # (B, C, H, W)

        if return_clean_features:
            return x_obfuscated, x
        return x_obfuscated

    def get_mask_sparsity(self) -> float:
        """
        Compute mask sparsity (fraction of obfuscated components).

        Higher = more privacy (more components obfuscated).

        Returns:
            sparsity ratio ρ = 1 - mean(mask)
        """
        with torch.no_grad():
            mask = self.get_mask()
            return 1.0 - mask.mean().item()

    def extra_repr(self) -> str:
        sparsity = self.get_mask_sparsity()
        return (
            f'height={self.height}, width={self.width}, channels={self.channels}, '
            f'noise_scale={self.noise_scale}, noise_amp={self.noise_amplification}, '
            f'mask_sparsity={sparsity:.3f}'
        )
