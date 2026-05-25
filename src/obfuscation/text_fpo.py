"""
SpectraShield — Frequency-Partitioned Obfuscation for Text (FPO)

Novel Component #1 (Text Mode): Client-side obfuscation for embeddings.

Pipeline:
    1. U = CayleyOrthogonal(d)        — Learnable orthogonal basis
    2. E_spec = E @ U                 — Project embeddings to spectral domain
    3. M = sigmoid(θ_mask_text)       — Learnable dimensional mask ∈ [0,1]^d
    4. N ~ 𝒩(0, σ²)                  — Sample Gaussian noise
    5. E'_spec = M⊙E_spec + (1-M)⊙(E_spec + α·N)  — Selective obfuscation
    6. E' = E'_spec @ U^T             — Project back to embedding space

The Cayley parametrization guarantees U remains orthogonal during training,
ensuring the transform is invertible and preserves embedding norms.

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
from typing import Optional

from ..utils.spectral_utils import CayleyOrthogonal


class TextFPO(nn.Module):
    """
    Frequency-Partitioned Obfuscation for text embeddings.

    Learns an orthogonal spectral basis to decompose text embeddings,
    then selectively obfuscates privacy-sensitive spectral dimensions
    while preserving task-relevant ones.

    Unlike images where DCT provides a natural frequency decomposition,
    text embeddings don't have a canonical spectral structure. We learn
    the optimal decomposition basis end-to-end via Cayley parametrization.

    Args:
        embed_dim: embedding dimension d (e.g., 768 for BERT, 300 for BiLSTM)
        noise_scale: σ — standard deviation of Gaussian noise
        noise_amplification: α — noise multiplier
        mask_init: initial value for mask logits
        use_cayley: if True, use Cayley parametrization for orthogonal basis.
                    If False, use a simple learned projection (faster but not strictly orthogonal).
    """

    def __init__(
        self,
        embed_dim: int,
        noise_scale: float = 0.1,
        noise_amplification: float = 1.0,
        mask_init: float = 0.0,
        use_cayley: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.noise_scale = noise_scale
        self.noise_amplification = noise_amplification
        self.use_cayley = use_cayley

        # Learnable spectral basis
        if use_cayley:
            self.spectral_basis = CayleyOrthogonal(embed_dim)
        else:
            # Simple learned projection (not guaranteed orthogonal)
            basis = torch.eye(embed_dim) + torch.randn(embed_dim, embed_dim) * 0.01
            self.spectral_basis_matrix = nn.Parameter(basis)

        # Learnable dimensional mask logits
        # Shape: (1, 1, d) for broadcasting with (B, L, d) embeddings
        self.mask_logits = nn.Parameter(
            torch.full((1, 1, embed_dim), mask_init)
        )

    def _get_basis(self) -> torch.Tensor:
        """Get the orthogonal basis matrix U."""
        if self.use_cayley:
            return self.spectral_basis()  # (d, d) orthogonal matrix
        else:
            return self.spectral_basis_matrix  # (d, d) learned matrix

    def get_mask(self) -> torch.Tensor:
        """Get the current dimensional mask (after sigmoid)."""
        return torch.sigmoid(self.mask_logits)  # (1, 1, d)

    def forward(
        self,
        embeddings: torch.Tensor,
        return_clean_features: bool = False,
    ) -> torch.Tensor:
        """
        Apply Frequency-Partitioned Obfuscation to text embeddings.

        Args:
            embeddings: input embeddings, shape (B, L, d) or (B, d)
                       where B=batch, L=sequence length, d=embedding dim
            return_clean_features: if True, also return unobfuscated embeddings

        Returns:
            obfuscated embeddings of same shape as input
            OR (obfuscated, clean) if return_clean_features is True
        """
        original_shape = embeddings.shape
        is_2d = embeddings.ndim == 2

        if is_2d:
            embeddings = embeddings.unsqueeze(1)  # (B, 1, d)

        # Step 1: Get orthogonal basis
        U = self._get_basis()  # (d, d)

        # Step 2: Project to spectral domain
        e_spec = torch.matmul(embeddings, U)  # (B, L, d)

        # Step 3: Get learnable mask
        mask = self.get_mask()  # (1, 1, d) — broadcasts over B and L

        # Step 4-5: Selective obfuscation
        noise = torch.randn_like(e_spec) * self.noise_scale
        e_spec_obf = mask * e_spec + (1 - mask) * (e_spec + self.noise_amplification * noise)

        # Step 6: Project back to embedding space
        U_T = U.t()  # U is orthogonal, so U^{-1} = U^T
        e_obfuscated = torch.matmul(e_spec_obf, U_T)  # (B, L, d)

        if is_2d:
            e_obfuscated = e_obfuscated.squeeze(1)

        if return_clean_features:
            clean = embeddings.squeeze(1) if is_2d else embeddings
            return e_obfuscated, clean

        return e_obfuscated

    def get_mask_sparsity(self) -> float:
        """Compute mask sparsity (fraction of obfuscated dimensions)."""
        with torch.no_grad():
            mask = self.get_mask()
            return 1.0 - mask.mean().item()

    def extra_repr(self) -> str:
        sparsity = self.get_mask_sparsity()
        return (
            f'embed_dim={self.embed_dim}, noise_scale={self.noise_scale}, '
            f'noise_amp={self.noise_amplification}, cayley={self.use_cayley}, '
            f'mask_sparsity={sparsity:.3f}'
        )
