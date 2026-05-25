"""
SpectraShield — Harmonic Gating Activation (HGA)

Novel Component #2: Server-side periodic activation function.

    HGA(x) = x · gate(x)
    gate(x) = 0.5 + 0.5 · sin(α·x + β)

Where α (frequency) and β (phase) are learnable per-channel parameters.

Advantages over PeriNet's SinLU:
  - Smooth everywhere (no hard rectification at zero-crossings)
  - Per-channel learnable frequency adapts to each feature's optimal periodicity
  - Magnitude-preserving (linear factor x retains input scale)
  - Bounded, stable gradients (no training instability)
  - No two-stage training required

Theorem 3 (Gradient Stability):
    |∂HGA/∂x| ≤ |gate(x)| + |x| · |α|/2 ≤ 1 + |x|·|α|/2
    The gradient is bounded and smooth for any input.

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class HarmonicGatingActivation(nn.Module):
    """
    Harmonic Gating Activation (HGA).

    A smooth, learnable, periodic-like activation function that replaces
    PeriNet's SinLU. The gating mechanism provides periodic modulation
    without hard rectification.

    HGA(x) = x · (0.5 + 0.5 · sin(α·x + β))

    The gate oscillates smoothly between 0 and 1, creating a periodic
    gating effect on the input. This is fundamentally different from
    SinLU's hard rectification (sin(x) if sin(x)≥0, else 0).

    Args:
        num_channels: number of channels for per-channel parameters.
                      If None, uses scalar α and β (shared across channels).
        init_alpha: initial frequency parameter (default: 1.0)
        init_beta: initial phase parameter (default: 0.0)
    """

    def __init__(
        self,
        num_channels: Optional[int] = None,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
    ):
        super().__init__()
        self.num_channels = num_channels

        if num_channels is not None:
            # Per-channel learnable parameters
            self.alpha = nn.Parameter(torch.full((num_channels,), init_alpha))
            self.beta = nn.Parameter(torch.full((num_channels,), init_beta))
        else:
            # Scalar parameters (shared)
            self.alpha = nn.Parameter(torch.tensor(init_alpha))
            self.beta = nn.Parameter(torch.tensor(init_beta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply HGA activation.

        Args:
            x: input tensor of shape (B, C, ...) for per-channel mode
               or any shape for scalar mode.

        Returns:
            Activated tensor of same shape as input.
        """
        if self.num_channels is not None and x.ndim >= 2:
            # Reshape alpha and beta for broadcasting: (1, C, 1, 1, ...)
            shape = [1, self.num_channels] + [1] * (x.ndim - 2)
            alpha = self.alpha.view(shape)
            beta = self.beta.view(shape)
        else:
            alpha = self.alpha
            beta = self.beta

        gate = 0.5 + 0.5 * torch.sin(alpha * x + beta)
        return x * gate

    def extra_repr(self) -> str:
        if self.num_channels is not None:
            return f'num_channels={self.num_channels}, alpha_mean={self.alpha.mean().item():.3f}, beta_mean={self.beta.mean().item():.3f}'
        else:
            return f'alpha={self.alpha.item():.3f}, beta={self.beta.item():.3f}'


def replace_relu_with_hga(
    model: nn.Module,
    init_alpha: float = 1.0,
    init_beta: float = 0.0,
) -> nn.Module:
    """
    Recursively replace all ReLU/GELU/SiLU activations in a model with HGA.

    This is used to convert standard backbones (AlexNet, VGG, ResNet, etc.)
    into SpectraShield-compatible models.

    For convolutional layers, uses per-channel HGA (num_channels matches
    the output channels of the preceding conv layer).
    For linear layers, uses scalar HGA.

    Args:
        model: the model to modify (in-place)
        init_alpha: initial frequency parameter
        init_beta: initial phase parameter

    Returns:
        Modified model with HGA activations
    """
    for name, module in model.named_children():
        if isinstance(module, (nn.ReLU, nn.GELU, nn.SiLU)):
            # Try to infer channel count from preceding layers
            num_channels = _infer_channels(model, name)
            hga = HarmonicGatingActivation(
                num_channels=num_channels,
                init_alpha=init_alpha,
                init_beta=init_beta,
            )
            setattr(model, name, hga)
        else:
            # Recurse into child modules
            replace_relu_with_hga(module, init_alpha, init_beta)

    return model


def _infer_channels(parent: nn.Module, activation_name: str) -> Optional[int]:
    """
    Try to infer the number of channels from the layer preceding the activation.

    Looks for Conv2d or BatchNorm2d layers that precede the named activation.

    Args:
        parent: parent module containing the activation
        activation_name: name of the activation module

    Returns:
        Number of channels if inferrable, else None (uses scalar HGA)
    """
    children = list(parent.named_children())
    for i, (name, module) in enumerate(children):
        if name == activation_name and i > 0:
            prev_name, prev_module = children[i - 1]
            if isinstance(prev_module, nn.Conv2d):
                return prev_module.out_channels
            elif isinstance(prev_module, (nn.BatchNorm2d, nn.GroupNorm)):
                return prev_module.num_features if hasattr(prev_module, 'num_features') else None
            elif isinstance(prev_module, nn.Linear):
                return None  # Use scalar for linear layers
    return None
