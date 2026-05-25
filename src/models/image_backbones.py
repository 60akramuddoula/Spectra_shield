"""
SpectraShield — Image Backbone Models

Implements five backbone architectures for CIFAR-10, matching PeriNet Table 2:
  1. SSAlexNet    — AlexNet adapted for 32×32 with HGA
  2. SSVGG16      — VGG-16 adapted for 32×32 with HGA
  3. SSResNet18   — ResNet-18 adapted for 32×32 with HGA
  4. SSDenseNet121 — DenseNet-121 adapted for 32×32 with HGA
  5. SSViT        — Vision Transformer (small) for 32×32 with HGA

All models replace standard activations (ReLU/GELU) with HGA.
All models accept 3×32×32 input and output 10-class logits.

The "SS" prefix denotes "SpectraShield" variants.

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from ..activations.hga import HarmonicGatingActivation


# =============================================================================
# 1. SSAlexNet — Adapted for 32×32 CIFAR-10
# =============================================================================

class SSAlexNet(nn.Module):
    """
    AlexNet adapted for CIFAR-10 (32×32) with HGA activations.

    Modifications from original AlexNet:
    - Reduced kernel sizes and strides for 32×32 input
    - HGA replaces ReLU throughout
    - Classifier adjusted for 10 classes

    [ASSUMED] Architecture adapted for small images — PeriNet paper
    does not specify AlexNet modifications for CIFAR-10.
    """

    def __init__(self, num_classes: int = 10, init_alpha: float = 1.0, init_beta: float = 0.0):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            HarmonicGatingActivation(num_channels=64, init_alpha=init_alpha, init_beta=init_beta),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32 -> 16

            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            HarmonicGatingActivation(num_channels=192, init_alpha=init_alpha, init_beta=init_beta),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16 -> 8

            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            HarmonicGatingActivation(num_channels=384, init_alpha=init_alpha, init_beta=init_beta),

            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            HarmonicGatingActivation(num_channels=256, init_alpha=init_alpha, init_beta=init_beta),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            HarmonicGatingActivation(num_channels=256, init_alpha=init_alpha, init_beta=init_beta),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8 -> 4
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 4096),
            HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before the final classifier (for FAL loss)."""
        x = self.features(x)
        x = torch.flatten(x, 1)
        # Pass through classifier up to last HGA (before final linear)
        for i, layer in enumerate(self.classifier):
            x = layer(x)
            if i == 4:  # After second linear + HGA
                return x
        return x


# =============================================================================
# 2. SSVGG16 — VGG-16 for 32×32 with HGA
# =============================================================================

class SSVGG16(nn.Module):
    """
    VGG-16 adapted for CIFAR-10 with HGA activations.

    [ASSUMED] VGG-16 variant (most common). PeriNet paper says "VGG"
    without specifying depth.
    """

    def __init__(self, num_classes: int = 10, init_alpha: float = 1.0, init_beta: float = 0.0):
        super().__init__()

        # VGG-16 configuration: [64, 64, M, 128, 128, M, 256, 256, 256, M, 512, 512, 512, M, 512, 512, 512, M]
        cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']

        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.append(nn.Conv2d(in_channels, v, kernel_size=3, padding=1))
                layers.append(nn.BatchNorm2d(v))
                layers.append(HarmonicGatingActivation(num_channels=v, init_alpha=init_alpha, init_beta=init_beta))
                in_channels = v

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before final linear."""
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier[0](x)  # Linear
        x = self.classifier[1](x)  # HGA
        return x


# =============================================================================
# 3. SSResNet18 — ResNet-18 for 32×32 with HGA
# =============================================================================

class BasicBlockHGA(nn.Module):
    """ResNet BasicBlock with HGA instead of ReLU."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, init_alpha=1.0, init_beta=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.hga1 = HarmonicGatingActivation(num_channels=planes, init_alpha=init_alpha, init_beta=init_beta)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.hga2 = HarmonicGatingActivation(num_channels=planes, init_alpha=init_alpha, init_beta=init_beta)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = self.hga1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.hga2(out)
        return out


class SSResNet18(nn.Module):
    """
    ResNet-18 adapted for CIFAR-10 with HGA activations.

    [ASSUMED] ResNet-18 (standard for 32×32). Uses 3×3 conv1 instead of
    7×7 + maxpool for small images.
    """

    def __init__(self, num_classes: int = 10, init_alpha: float = 1.0, init_beta: float = 0.0):
        super().__init__()
        self.in_planes = 64

        # Modified stem for 32×32 (no 7×7 conv, no maxpool)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.hga1 = HarmonicGatingActivation(num_channels=64, init_alpha=init_alpha, init_beta=init_beta)

        self.layer1 = self._make_layer(64, 2, stride=1, init_alpha=init_alpha, init_beta=init_beta)
        self.layer2 = self._make_layer(128, 2, stride=2, init_alpha=init_alpha, init_beta=init_beta)
        self.layer3 = self._make_layer(256, 2, stride=2, init_alpha=init_alpha, init_beta=init_beta)
        self.layer4 = self._make_layer(512, 2, stride=2, init_alpha=init_alpha, init_beta=init_beta)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride, init_alpha, init_beta):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlockHGA(self.in_planes, planes, s, init_alpha, init_beta))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.hga1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before final FC."""
        out = self.hga1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return out


# =============================================================================
# 4. SSDenseNet121 — DenseNet-121 for 32×32 with HGA
# =============================================================================

class _DenseLayerHGA(nn.Module):
    """Single DenseNet layer with HGA."""

    def __init__(self, in_channels, growth_rate, bn_size, init_alpha, init_beta):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.hga1 = HarmonicGatingActivation(num_channels=in_channels, init_alpha=init_alpha, init_beta=init_beta)
        self.conv1 = nn.Conv2d(in_channels, bn_size * growth_rate, kernel_size=1, bias=False)

        self.bn2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.hga2 = HarmonicGatingActivation(num_channels=bn_size * growth_rate, init_alpha=init_alpha, init_beta=init_beta)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        new_features = self.conv1(self.hga1(self.bn1(x)))
        new_features = self.conv2(self.hga2(self.bn2(new_features)))
        return torch.cat([x, new_features], 1)


class _DenseBlockHGA(nn.Module):
    """DenseNet dense block with HGA."""

    def __init__(self, num_layers, in_channels, growth_rate, bn_size, init_alpha, init_beta):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(_DenseLayerHGA(
                in_channels + i * growth_rate, growth_rate, bn_size, init_alpha, init_beta
            ))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class _TransitionHGA(nn.Module):
    """DenseNet transition layer with HGA."""

    def __init__(self, in_channels, out_channels, init_alpha, init_beta):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.hga = HarmonicGatingActivation(num_channels=in_channels, init_alpha=init_alpha, init_beta=init_beta)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.conv(self.hga(self.bn(x))))


class SSDenseNet121(nn.Module):
    """
    DenseNet-121 adapted for CIFAR-10 with HGA activations.

    [ASSUMED] DenseNet-121 variant (most common). Growth rate=32.
    """

    def __init__(self, num_classes: int = 10, growth_rate: int = 32, init_alpha: float = 1.0, init_beta: float = 0.0):
        super().__init__()

        num_init_features = 64
        block_config = (6, 12, 24, 16)  # DenseNet-121
        bn_size = 4

        # Initial convolution (adapted for 32×32)
        self.features = nn.Sequential()
        self.features.add_module('conv0', nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False))
        self.features.add_module('norm0', nn.BatchNorm2d(num_init_features))
        self.features.add_module('hga0', HarmonicGatingActivation(num_channels=num_init_features, init_alpha=init_alpha, init_beta=init_beta))

        # Dense blocks + transitions
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlockHGA(num_layers, num_features, growth_rate, bn_size, init_alpha, init_beta)
            self.features.add_module(f'denseblock{i+1}', block)
            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _TransitionHGA(num_features, num_features // 2, init_alpha, init_beta)
                self.features.add_module(f'transition{i+1}', trans)
                num_features = num_features // 2

        # Final batch norm
        self.features.add_module('norm_final', nn.BatchNorm2d(num_features))
        self.features.add_module('hga_final', HarmonicGatingActivation(num_channels=num_features, init_alpha=init_alpha, init_beta=init_beta))

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_features, num_classes)
        self._num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        out = self.avgpool(features)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before final classifier."""
        features = self.features(x)
        out = self.avgpool(features)
        out = torch.flatten(out, 1)
        return out


# =============================================================================
# 5. SSViT — Vision Transformer for 32×32 with HGA
# =============================================================================

class PatchEmbedding(nn.Module):
    """Split image into patches and project to embedding dimension."""

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=256):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class TransformerBlockHGA(nn.Module):
    """Transformer block with HGA in the MLP."""

    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1, init_alpha=1.0, init_beta=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x


class SSViT(nn.Module):
    """
    Vision Transformer adapted for CIFAR-10 with HGA activations.

    [ASSUMED] Small ViT configuration for 32×32 images:
    - patch_size=4 (8×8 = 64 patches)
    - embed_dim=256
    - 6 layers, 8 heads
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # CLS token and positional embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.Sequential(*[
            TransformerBlockHGA(embed_dim, num_heads, mlp_ratio, dropout, init_alpha, init_beta)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        x = self.patch_embed(x)  # (B, num_patches, embed_dim)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, num_patches+1, embed_dim)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.blocks(x)
        x = self.norm(x)

        # Use CLS token for classification
        cls_output = x[:, 0]
        return self.head(cls_output)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CLS token features before classification head."""
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.blocks(x)
        x = self.norm(x)
        return x[:, 0]


# =============================================================================
# Factory function
# =============================================================================

def get_image_backbone(
    name: str,
    num_classes: int = 10,
    init_alpha: float = 1.0,
    init_beta: float = 0.0,
    **kwargs,
) -> nn.Module:
    """
    Create an image backbone model by name.

    Args:
        name: one of 'alexnet', 'vgg16', 'resnet18', 'densenet121', 'vit'
        num_classes: number of output classes
        init_alpha: HGA initial frequency
        init_beta: HGA initial phase

    Returns:
        Model instance
    """
    name = name.lower().strip()

    if name == 'alexnet':
        return SSAlexNet(num_classes, init_alpha, init_beta)
    elif name == 'vgg16':
        return SSVGG16(num_classes, init_alpha, init_beta)
    elif name == 'resnet18':
        return SSResNet18(num_classes, init_alpha, init_beta)
    elif name == 'densenet121':
        return SSDenseNet121(num_classes, init_alpha, init_beta)
    elif name == 'vit':
        return SSViT(
            num_classes=num_classes,
            patch_size=kwargs.get('patch_size', 4),
            embed_dim=kwargs.get('embed_dim', 256),
            num_heads=kwargs.get('num_heads', 8),
            num_layers=kwargs.get('num_layers', 6),
            mlp_ratio=kwargs.get('mlp_ratio', 4.0),
            init_alpha=init_alpha,
            init_beta=init_beta,
        )
    else:
        raise ValueError(f"Unknown image backbone: {name}. Choose from: alexnet, vgg16, resnet18, densenet121, vit")
