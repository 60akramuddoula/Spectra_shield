"""
SpectraShield — Text Backbone Models

Implements five text backbone architectures for FiQA, matching PeriNet Table 4:
  1. SSBiLSTM    — Bidirectional LSTM with HGA
  2. SSTextCNN   — Kim-style CNN with HGA
  3. SSTransEnc  — Transformer Encoder with HGA
  4. SSBERT      — BERT (bert-base-uncased) with HGA in FFN
  5. SSRoBERTa   — RoBERTa (roberta-base) with HGA in FFN

All models output 3-class logits for FiQA sentiment classification.
Non-transformer models use word embeddings; transformers use pretrained tokenizers.

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Any

from ..activations.hga import HarmonicGatingActivation


# =============================================================================
# 1. SSBiLSTM — Bidirectional LSTM
# =============================================================================

class SSBiLSTM(nn.Module):
    """
    Bidirectional LSTM with HGA activation.

    [ASSUMED] Config: hidden_dim=256, num_layers=2, dropout=0.3.
    PeriNet paper does not specify BiLSTM hyperparameters.
    """

    def __init__(
        self,
        vocab_size: int = 30000,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.hga = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional
        self._feature_dim = hidden_dim * 2

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            input_ids: token indices, shape (B, L)
            attention_mask: optional mask, shape (B, L)

        Returns:
            logits: shape (B, num_classes)
        """
        embedded = self.embedding(input_ids)  # (B, L, embed_dim)
        output, (hidden, _) = self.lstm(embedded)  # output: (B, L, hidden*2)

        # Concatenate final hidden states from both directions
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (B, hidden*2)

        features = self.hga(hidden_cat)
        features = self.dropout(features)
        logits = self.fc(features)
        return logits

    def get_features(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Extract features before final classifier."""
        embedded = self.embedding(input_ids)
        _, (hidden, _) = self.lstm(embedded)
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.hga(hidden_cat)

    def get_embedding_dim(self) -> int:
        return self.embedding.embedding_dim


# =============================================================================
# 2. SSTextCNN — Kim-style CNN
# =============================================================================

class SSTextCNN(nn.Module):
    """
    Kim (2014)-style TextCNN with HGA activation.

    [ASSUMED] Config: filters=[3,4,5]×100, dropout=0.5.
    Standard Kim CNN settings.
    """

    def __init__(
        self,
        vocab_size: int = 30000,
        embedding_dim: int = 300,
        filter_sizes: list = None,
        num_filters: int = 100,
        num_classes: int = 3,
        dropout: float = 0.5,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
        pad_idx: int = 0,
    ):
        super().__init__()
        if filter_sizes is None:
            filter_sizes = [3, 4, 5]

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)

        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])

        self.hga = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
        self._feature_dim = num_filters * len(filter_sizes)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.embedding(input_ids)  # (B, L, embed_dim)
        embedded = embedded.transpose(1, 2)  # (B, embed_dim, L)

        conv_outputs = []
        for conv in self.convs:
            c = conv(embedded)  # (B, num_filters, L-fs+1)
            c = self.hga(c)
            c = F.max_pool1d(c, c.size(2)).squeeze(2)  # (B, num_filters)
            conv_outputs.append(c)

        features = torch.cat(conv_outputs, dim=1)  # (B, num_filters * len(filter_sizes))
        features = self.dropout(features)
        logits = self.fc(features)
        return logits

    def get_features(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.embedding(input_ids).transpose(1, 2)
        conv_outputs = []
        for conv in self.convs:
            c = self.hga(conv(embedded))
            c = F.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outputs.append(c)
        return torch.cat(conv_outputs, dim=1)

    def get_embedding_dim(self) -> int:
        return self.embedding.embedding_dim


# =============================================================================
# 3. SSTransEnc — Transformer Encoder
# =============================================================================

class SSTransEnc(nn.Module):
    """
    Small Transformer Encoder with HGA activation.

    [ASSUMED] Config: dim=256, 2 layers, 8 heads, ff_dim=512.
    PeriNet paper refers to "TransEnc" without specific config.
    """

    def __init__(
        self,
        vocab_size: int = 30000,
        embedding_dim: int = 300,
        model_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 2,
        ff_dim: int = 512,
        num_classes: int = 3,
        max_seq_length: int = 128,
        dropout: float = 0.1,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.input_proj = nn.Linear(embedding_dim, model_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_length, model_dim) * 0.02)
        self.pos_drop = nn.Dropout(dropout)

        # Build transformer encoder layers with HGA in feedforward
        encoder_layers = []
        for _ in range(num_layers):
            layer = nn.TransformerEncoderLayer(
                d_model=model_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation='relu',  # Will be replaced below
                batch_first=True,
            )
            # Replace the ReLU activation in the feedforward with HGA
            layer.activation = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)
            # PyTorch's TransformerEncoderLayer calls self.activation in forward
            # We need to handle this properly — override the linear1/linear2 forward
            encoder_layers.append(layer)

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=model_dim, nhead=num_heads, dim_feedforward=ff_dim,
                dropout=dropout, batch_first=True,
            ),
            num_layers=num_layers,
        )
        # Replace activations in all encoder layers
        for layer in self.encoder.layers:
            layer.activation = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)

        self.hga_out = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)
        self.fc = nn.Linear(model_dim, num_classes)
        self._feature_dim = model_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.embedding(input_ids)  # (B, L, embed_dim)
        x = self.input_proj(embedded)  # (B, L, model_dim)

        # Add positional embedding
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        x = self.pos_drop(x)

        # Create padding mask for transformer
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)

        # Encode
        encoded = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Mean pooling over sequence
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (encoded * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)
        else:
            pooled = encoded.mean(dim=1)

        features = self.hga_out(pooled)
        logits = self.fc(features)
        return logits

    def get_features(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        x = self.input_proj(embedded)
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        x = self.pos_drop(x)
        src_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        encoded = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (encoded * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)
        else:
            pooled = encoded.mean(dim=1)
        return self.hga_out(pooled)

    def get_embedding_dim(self) -> int:
        return self.embedding.embedding_dim


# =============================================================================
# 4. SSBERT — BERT with HGA
# =============================================================================

class SSBERT(nn.Module):
    """
    BERT (bert-base-uncased) with HGA activation in feedforward layers.

    [PAPER] §5.1: "BERT and RoBERTa are instantiated using public checkpoints
    pre-trained on the English Wikipedia and BookCorpus datasets."

    We load the pretrained BERT and replace GELU activations with HGA
    in the feedforward layers, matching PeriNet's approach of replacing
    ReLU with SinLU.
    """

    def __init__(
        self,
        pretrained_name: str = "bert-base-uncased",
        num_classes: int = 3,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        from transformers import BertModel

        self.bert = BertModel.from_pretrained(pretrained_name)
        hidden_size = self.bert.config.hidden_size  # 768

        # Replace GELU/ReLU activations in BERT's feedforward layers with HGA
        self._replace_activations(init_alpha, init_beta)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self._feature_dim = hidden_size

    def _replace_activations(self, init_alpha: float, init_beta: float):
        """Replace activation functions in BERT's intermediate layers."""
        for layer in self.bert.encoder.layer:
            # BERT uses gelu in the intermediate dense layer
            # We replace the activation by overriding the intermediate forward
            original_intermediate = layer.intermediate
            hga = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)

            # Create a wrapper that uses HGA instead of the original activation
            class HGAIntermediate(nn.Module):
                def __init__(self, dense, activation):
                    super().__init__()
                    self.dense = dense
                    self.hga = activation

                def forward(self, hidden_states):
                    hidden_states = self.dense(hidden_states)
                    hidden_states = self.hga(hidden_states)
                    return hidden_states

            layer.intermediate = HGAIntermediate(original_intermediate.dense, hga)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output  # (B, 768)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

    def get_features(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.pooler_output

    def get_embedding_dim(self) -> int:
        return self.bert.config.hidden_size


# =============================================================================
# 5. SSRoBERTa — RoBERTa with HGA
# =============================================================================

class SSRoBERTa(nn.Module):
    """
    RoBERTa (roberta-base) with HGA activation in feedforward layers.

    [PAPER] §5.1: Uses public checkpoints from English Wikipedia + BookCorpus.
    """

    def __init__(
        self,
        pretrained_name: str = "roberta-base",
        num_classes: int = 3,
        init_alpha: float = 1.0,
        init_beta: float = 0.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        from transformers import RobertaModel

        self.roberta = RobertaModel.from_pretrained(pretrained_name)
        hidden_size = self.roberta.config.hidden_size  # 768

        # Replace activations with HGA
        self._replace_activations(init_alpha, init_beta)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self._feature_dim = hidden_size

    def _replace_activations(self, init_alpha: float, init_beta: float):
        """Replace activation functions in RoBERTa's intermediate layers."""
        for layer in self.roberta.encoder.layer:
            original_intermediate = layer.intermediate
            hga = HarmonicGatingActivation(init_alpha=init_alpha, init_beta=init_beta)

            class HGAIntermediate(nn.Module):
                def __init__(self, dense, activation):
                    super().__init__()
                    self.dense = dense
                    self.hga = activation

                def forward(self, hidden_states):
                    hidden_states = self.dense(hidden_states)
                    hidden_states = self.hga(hidden_states)
                    return hidden_states

            layer.intermediate = HGAIntermediate(original_intermediate.dense, hga)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        # RoBERTa doesn't have a pooler by default; use mean pooling
        last_hidden = outputs.last_hidden_state  # (B, L, 768)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

    def get_features(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return pooled

    def get_embedding_dim(self) -> int:
        return self.roberta.config.hidden_size


# =============================================================================
# Factory function
# =============================================================================

def get_text_backbone(
    name: str,
    num_classes: int = 3,
    init_alpha: float = 1.0,
    init_beta: float = 0.0,
    **kwargs,
) -> nn.Module:
    """
    Create a text backbone model by name.

    Args:
        name: one of 'bilstm', 'textcnn', 'transenc', 'bert', 'roberta'
        num_classes: number of output classes
        init_alpha: HGA initial frequency
        init_beta: HGA initial phase
        **kwargs: additional model-specific arguments

    Returns:
        Model instance
    """
    name = name.lower().strip()

    if name == 'bilstm':
        return SSBiLSTM(
            vocab_size=kwargs.get('vocab_size', 30000),
            embedding_dim=kwargs.get('embedding_dim', 300),
            hidden_dim=kwargs.get('hidden_dim', 256),
            num_layers=kwargs.get('num_layers', 2),
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.3),
            init_alpha=init_alpha,
            init_beta=init_beta,
        )
    elif name == 'textcnn':
        return SSTextCNN(
            vocab_size=kwargs.get('vocab_size', 30000),
            embedding_dim=kwargs.get('embedding_dim', 300),
            filter_sizes=kwargs.get('filter_sizes', [3, 4, 5]),
            num_filters=kwargs.get('num_filters', 100),
            num_classes=num_classes,
            dropout=kwargs.get('dropout', 0.5),
            init_alpha=init_alpha,
            init_beta=init_beta,
        )
    elif name == 'transenc':
        return SSTransEnc(
            vocab_size=kwargs.get('vocab_size', 30000),
            embedding_dim=kwargs.get('embedding_dim', 300),
            model_dim=kwargs.get('embed_dim', 256),
            num_heads=kwargs.get('num_heads', 8),
            num_layers=kwargs.get('num_layers', 2),
            ff_dim=kwargs.get('ff_dim', 512),
            num_classes=num_classes,
            max_seq_length=kwargs.get('max_seq_length', 128),
            dropout=kwargs.get('dropout', 0.1),
            init_alpha=init_alpha,
            init_beta=init_beta,
        )
    elif name == 'bert':
        return SSBERT(
            pretrained_name=kwargs.get('pretrained', 'bert-base-uncased'),
            num_classes=num_classes,
            init_alpha=init_alpha,
            init_beta=init_beta,
        )
    elif name == 'roberta':
        return SSRoBERTa(
            pretrained_name=kwargs.get('pretrained', 'roberta-base'),
            num_classes=num_classes,
            init_alpha=init_alpha,
            init_beta=init_beta,
        )
    else:
        raise ValueError(f"Unknown text backbone: {name}. Choose from: bilstm, textcnn, transenc, bert, roberta")


def is_transformer_model(name: str) -> bool:
    """Check if a model name corresponds to a pretrained transformer."""
    return name.lower().strip() in ('bert', 'roberta')
