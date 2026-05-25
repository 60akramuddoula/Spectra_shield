"""
SpectraShield — Spectral Utilities

Provides:
  - 2D DCT / IDCT for image-domain frequency transforms
  - Cayley parametrization for learnable orthogonal matrices (text mode)
  - Frequency mask visualization helpers

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


# =============================================================================
# 2D Discrete Cosine Transform (Type-II) — pure PyTorch
# =============================================================================
# We implement DCT-II and its inverse (DCT-III) directly in PyTorch
# so that gradients flow through the transform for end-to-end training.
# This avoids dependency on torch_dct which may have compatibility issues.

def _dct1d(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    1D DCT-II along a given dimension.

    Uses the O(N log N) approach via FFT:
        DCT-II(x)[k] = 2 * Re( exp(-j*pi*k/(2N)) * FFT(v)[k] )
    where v is a rearrangement of x.
    """
    N = x.shape[dim]

    # Rearrange: v = [x[0], x[2], x[4], ..., x[N-1], x[N-2], ..., x[1]]
    # (even-indexed elements first, then odd-indexed in reverse)
    indices_even = torch.arange(0, N, 2, device=x.device)
    indices_odd = torch.arange(N - 1 - (N % 2 == 0), -1, -2, device=x.device)
    perm = torch.cat([indices_even, indices_odd])
    v = torch.index_select(x, dim, perm)

    # FFT
    V = torch.fft.fft(v, dim=dim)

    # Multiply by phase factor exp(-j*pi*k/(2N))
    k = torch.arange(N, device=x.device, dtype=x.dtype)
    # Reshape k for broadcasting
    shape = [1] * x.ndim
    shape[dim] = N
    k = k.reshape(shape)
    phase = torch.exp(-1j * np.pi * k / (2 * N))

    result = 2.0 * torch.real(V * phase)
    return result


def _idct1d(X: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    1D inverse DCT (DCT-III) along a given dimension.

    The DCT-III is the inverse of DCT-II (up to normalization factor 1/(2N)).
    We use the FFT-based O(N log N) approach.
    """
    N = X.shape[dim]

    # Multiply by phase factor exp(j*pi*k/(2N)) and take real part of IFFT
    k = torch.arange(N, device=X.device, dtype=X.dtype)
    shape = [1] * X.ndim
    shape[dim] = N
    k = k.reshape(shape)

    # Construct the complex sequence
    phase = torch.exp(1j * np.pi * k / (2 * N))
    X_complex = X.to(torch.complex64) if not X.is_complex() else X
    V = X_complex * phase

    # IFFT
    v = torch.fft.ifft(V, dim=dim)
    v = torch.real(v)

    # Undo the rearrangement
    result = torch.zeros_like(v)
    indices_even = torch.arange(0, N, 2, device=X.device)
    indices_odd = torch.arange(N - 1 - (N % 2 == 0), -1, -2, device=X.device)
    perm = torch.cat([indices_even, indices_odd])

    # Scatter back
    inv_perm = torch.zeros(N, dtype=torch.long, device=X.device)
    inv_perm[perm] = torch.arange(N, device=X.device)
    result = torch.index_select(v, dim, inv_perm)

    return result * N  # Scale factor for proper inversion


def dct2d(x: torch.Tensor) -> torch.Tensor:
    """
    2D DCT-II on the last two dimensions of x.

    Args:
        x: tensor of shape (..., H, W)

    Returns:
        DCT coefficients of shape (..., H, W)
    """
    return _dct1d(_dct1d(x, dim=-1), dim=-2)


def idct2d(X: torch.Tensor) -> torch.Tensor:
    """
    2D inverse DCT (DCT-III) on the last two dimensions of X.

    Args:
        X: DCT coefficients of shape (..., H, W)

    Returns:
        Reconstructed tensor of shape (..., H, W)
    """
    result = _idct1d(_idct1d(X, dim=-2), dim=-1)
    H, W = X.shape[-2], X.shape[-1]
    return result / (4 * H * W)  # Normalization for 2D DCT-II inversion


# =============================================================================
# Cayley Parametrization for Orthogonal Matrices
# =============================================================================

class CayleyOrthogonal(nn.Module):
    """
    Learnable orthogonal matrix via the Cayley parametrization.

    For a skew-symmetric matrix A (A = -A^T), the Cayley transform
    Q = (I - A)(I + A)^{-1} produces an orthogonal matrix Q.

    This ensures Q^T Q = I during training without explicit constraints.

    Used in TextFPO to learn an orthogonal spectral basis for text embeddings.
    """

    def __init__(self, dim: int):
        """
        Args:
            dim: dimension of the orthogonal matrix (d × d)
        """
        super().__init__()
        self.dim = dim
        # Learnable skew-symmetric parameters (upper triangle)
        # Number of free parameters = d*(d-1)/2
        self.skew_params = nn.Parameter(torch.randn(dim, dim) * 0.01)

    def _get_skew_symmetric(self) -> torch.Tensor:
        """Construct skew-symmetric matrix A from parameters."""
        A = self.skew_params - self.skew_params.t()
        return A

    def forward(self) -> torch.Tensor:
        """
        Compute the orthogonal matrix Q via Cayley transform.

        Returns:
            Q: orthogonal matrix of shape (dim, dim)
        """
        A = self._get_skew_symmetric()
        I = torch.eye(self.dim, device=A.device, dtype=A.dtype)
        # Q = (I - A) @ (I + A)^{-1}
        Q = torch.linalg.solve(I + A, I - A)
        return Q


# =============================================================================
# Frequency Mask Visualization
# =============================================================================

def visualize_frequency_mask(
    mask_logits: torch.Tensor,
    save_path: Optional[str] = None
) -> np.ndarray:
    """
    Visualize the learned frequency mask as a heatmap.

    The mask shows which frequency components are preserved (bright)
    vs. obfuscated (dark), providing interpretability for SpectraShield.

    Args:
        mask_logits: raw logits before sigmoid, shape (H, W) or (d,)
        save_path: optional path to save the visualization

    Returns:
        mask_values: numpy array of mask values in [0, 1]
    """
    mask = torch.sigmoid(mask_logits).detach().cpu().numpy()

    if save_path is not None:
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            if mask.ndim == 1:
                ax.bar(range(len(mask)), mask)
                ax.set_xlabel('Spectral Dimension')
                ax.set_ylabel('Preservation Strength')
                ax.set_title('SpectraShield: Learned Spectral Mask (Text)')
            else:
                im = ax.imshow(mask, cmap='RdYlGn', vmin=0, vmax=1)
                plt.colorbar(im, ax=ax)
                ax.set_xlabel('Frequency (horizontal)')
                ax.set_ylabel('Frequency (vertical)')
                ax.set_title('SpectraShield: Learned Frequency Mask (Image)')
            fig.tight_layout()
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
        except ImportError:
            pass  # matplotlib not available, skip visualization

    return mask


def compute_mask_sparsity(mask_logits: torch.Tensor) -> float:
    """
    Compute the effective sparsity of the mask (fraction of obfuscated components).

    A higher sparsity means more privacy (more components are obfuscated).

    Args:
        mask_logits: raw logits before sigmoid

    Returns:
        sparsity ratio ρ = 1 - mean(sigmoid(logits))
    """
    mask = torch.sigmoid(mask_logits)
    return 1.0 - mask.mean().item()
