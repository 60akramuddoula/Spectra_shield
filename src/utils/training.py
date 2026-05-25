"""
SpectraShield — Unified Training Loop

Provides a single training function for both image and text experiments.
Handles the SpectraShield-specific pipeline:
    1. Apply FPO obfuscation to input
    2. Forward through backbone
    3. Compute task loss (CE) + FAL loss + mask sparsity loss
    4. Backpropagate and update all parameters (backbone, FPO mask, HGA params)

This is END-TO-END training — no two-stage warm-up like PeriNet.

Author: SpectraShield Team (ICDM 2026)
"""

import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Optional, Tuple, Any

from ..losses.frequency_alignment import FrequencyAlignmentLoss
from .metrics import compute_accuracy, compute_f1_macro, MetricsTracker


def train_one_epoch(
    model: nn.Module,
    obfuscator: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    fal_criterion: FrequencyAlignmentLoss,
    device: torch.device,
    epoch: int,
    modality: str = 'image',
    gradient_clip: float = 0.0,
) -> Dict[str, float]:
    """
    Train for one epoch.

    Args:
        model: backbone model
        obfuscator: FPO module (ImageFPO or TextFPO)
        train_loader: training data loader
        optimizer: optimizer for all parameters
        criterion: task loss (CrossEntropyLoss)
        fal_criterion: SpectraShield's FAL + mask sparsity loss
        device: computation device
        epoch: current epoch number
        modality: 'image' or 'text'
        gradient_clip: max gradient norm (0 = no clipping)

    Returns:
        Dictionary of averaged metrics for the epoch
    """
    model.train()
    obfuscator.train()

    total_loss = 0.0
    total_task_loss = 0.0
    total_fal_loss = 0.0
    total_mask_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', leave=False)

    for batch_idx, batch in enumerate(pbar):
        if modality == 'image':
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)

            # Apply FPO obfuscation (returns both obfuscated and clean)
            inputs_obf, inputs_clean = obfuscator(inputs, return_clean_features=True)

            # Forward pass — obfuscated input
            logits = model(inputs_obf)

            # Get features for FAL loss
            with torch.no_grad():
                features_clean = model.get_features(inputs_clean)
            features_obf = model.get_features(inputs_obf)

        else:  # text
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['labels'].to(device)

            # Get embeddings from model's embedding layer
            if hasattr(model, 'embedding'):
                raw_embeddings = model.embedding(input_ids)
            elif hasattr(model, 'bert'):
                raw_embeddings = model.bert.embeddings(input_ids)
            elif hasattr(model, 'roberta'):
                raw_embeddings = model.roberta.embeddings(input_ids)
            else:
                raw_embeddings = None

            if raw_embeddings is not None:
                # Apply text FPO to embeddings
                embeddings_obf, embeddings_clean = obfuscator(
                    raw_embeddings, return_clean_features=True
                )

                # Forward through model with obfuscated embeddings
                # For non-transformer models, we need to bypass the embedding layer
                logits = _forward_with_embeddings(model, embeddings_obf, attention_mask)

                # Features for FAL
                with torch.no_grad():
                    features_clean = _get_features_with_embeddings(model, embeddings_clean, attention_mask)
                features_obf = _get_features_with_embeddings(model, embeddings_obf, attention_mask)
            else:
                # Fallback: no embedding access, just forward normally
                logits = model(input_ids, attention_mask)
                features_clean = features_obf = None

        # Task loss
        task_loss = criterion(logits, targets)

        # FAL loss + mask sparsity
        if features_clean is not None and features_obf is not None:
            mask = obfuscator.get_mask()
            total_combined_loss, loss_dict = fal_criterion(
                features_obf, features_clean, mask, task_loss
            )
        else:
            total_combined_loss = task_loss
            loss_dict = {'task_loss': task_loss.item(), 'fal_loss': 0.0, 'mask_loss': 0.0, 'total_loss': task_loss.item()}

        # Backward pass
        optimizer.zero_grad()
        total_combined_loss.backward()

        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(obfuscator.parameters()),
                gradient_clip,
            )

        optimizer.step()

        # Track metrics
        total_loss += loss_dict['total_loss']
        total_task_loss += loss_dict['task_loss']
        total_fal_loss += loss_dict.get('fal_loss', 0.0)
        total_mask_loss += loss_dict.get('mask_loss', 0.0)

        pred = logits.argmax(dim=-1)
        total_correct += (pred == targets).sum().item()
        total_samples += targets.size(0)

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss_dict['total_loss']:.4f}",
            'acc': f"{100.0 * total_correct / total_samples:.1f}%",
        })

    num_batches = len(train_loader)
    return {
        'train_loss': total_loss / num_batches,
        'train_task_loss': total_task_loss / num_batches,
        'train_fal_loss': total_fal_loss / num_batches,
        'train_mask_loss': total_mask_loss / num_batches,
        'train_accuracy': 100.0 * total_correct / total_samples,
        'mask_sparsity': obfuscator.get_mask_sparsity(),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    obfuscator: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    modality: str = 'image',
    metric: str = 'accuracy',
) -> Dict[str, float]:
    """
    Evaluate model on test set.

    Args:
        model: backbone model
        obfuscator: FPO module
        test_loader: test data loader
        criterion: task loss
        device: computation device
        modality: 'image' or 'text'
        metric: 'accuracy' or 'f1_macro'

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    obfuscator.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in test_loader:
        if modality == 'image':
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)

            inputs_obf = obfuscator(inputs)
            logits = model(inputs_obf)
        else:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['labels'].to(device)

            if hasattr(model, 'embedding'):
                raw_embeddings = model.embedding(input_ids)
            elif hasattr(model, 'bert'):
                raw_embeddings = model.bert.embeddings(input_ids)
            elif hasattr(model, 'roberta'):
                raw_embeddings = model.roberta.embeddings(input_ids)
            else:
                raw_embeddings = None

            if raw_embeddings is not None:
                embeddings_obf = obfuscator(raw_embeddings)
                logits = _forward_with_embeddings(model, embeddings_obf, attention_mask)
            else:
                logits = model(input_ids, attention_mask)

        loss = criterion(logits, targets)
        total_loss += loss.item()

        all_preds.append(logits.cpu())
        all_targets.append(targets.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    results = {
        'test_loss': total_loss / len(test_loader),
    }

    if metric == 'accuracy':
        results['test_accuracy'] = compute_accuracy(all_preds, all_targets)
    elif metric == 'f1_macro':
        results['test_f1'] = compute_f1_macro(all_preds, all_targets)
    else:
        results['test_accuracy'] = compute_accuracy(all_preds, all_targets)
        results['test_f1'] = compute_f1_macro(all_preds, all_targets)

    return results


def train_model(
    model: nn.Module,
    obfuscator: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    modality: str = 'image',
    save_dir: str = 'results/checkpoints',
) -> Dict[str, Any]:
    """
    Full training pipeline for SpectraShield.

    Args:
        model: backbone model
        obfuscator: FPO module
        train_loader: training data loader
        test_loader: test data loader
        config: training configuration dictionary
        device: computation device
        modality: 'image' or 'text'
        save_dir: directory to save checkpoints

    Returns:
        Dictionary with training history and best results
    """
    os.makedirs(save_dir, exist_ok=True)

    # Move to device
    model = model.to(device)
    obfuscator = obfuscator.to(device)

    # Loss functions
    criterion = nn.CrossEntropyLoss()

    # Extract config
    if modality == 'image':
        training_cfg = config.get('training', {})
        ss_cfg = config.get('spectrashield', {})
    else:
        # Determine if transformer model
        backbone_name = config.get('backbone_name', '')
        is_transformer = backbone_name.lower() in ('bert', 'roberta')
        training_cfg = config.get('training_transformer' if is_transformer else 'training_standard', {})
        ss_cfg = config.get('spectrashield', {})

    epochs = training_cfg.get('epochs', 100)
    lr = training_cfg.get('learning_rate', 0.001)
    weight_decay = training_cfg.get('weight_decay', 0.0001)
    gradient_clip = config.get('training_common', {}).get('gradient_clip', 0.0)
    optimizer_name = training_cfg.get('optimizer', 'adam')

    fal_weight = ss_cfg.get('loss', {}).get('fal_weight', 0.1)
    mask_sparsity_weight = ss_cfg.get('loss', {}).get('mask_sparsity_weight', 0.01)

    # FAL criterion
    fal_criterion = FrequencyAlignmentLoss(
        fal_weight=fal_weight,
        mask_sparsity_weight=mask_sparsity_weight,
    )

    # Optimizer — all parameters (backbone + obfuscator mask + HGA params)
    all_params = list(model.parameters()) + list(obfuscator.parameters())

    if optimizer_name.lower() == 'adamw':
        optimizer = optim.AdamW(all_params, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(all_params, lr=lr, weight_decay=weight_decay)

    # Scheduler
    scheduler_name = training_cfg.get('scheduler', 'cosine')
    if scheduler_name == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_name == 'step':
        step_size = training_cfg.get('scheduler_step_size', 7)
        gamma = training_cfg.get('scheduler_gamma', 0.5)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_name == 'linear_warmup':
        warmup_ratio = training_cfg.get('warmup_ratio', 0.1)
        total_steps = len(train_loader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            return max(0.0, 1.0 - (step - warmup_steps) / (total_steps - warmup_steps))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    # Metric
    eval_cfg = config.get('evaluation', {})
    metric = eval_cfg.get('metric', 'accuracy')

    # Training loop
    tracker = MetricsTracker()
    best_metric = 0.0
    best_epoch = 0

    print(f"\n{'='*60}")
    print(f"SpectraShield Training — {modality.upper()} mode")
    print(f"Backbone: {config.get('backbone_name', 'unknown')}")
    print(f"Epochs: {epochs}, LR: {lr}, Device: {device}")
    print(f"FAL weight: {fal_weight}, Mask sparsity weight: {mask_sparsity_weight}")
    print(f"{'='*60}\n")

    for epoch in range(1, epochs + 1):
        # Train
        train_metrics = train_one_epoch(
            model, obfuscator, train_loader, optimizer, criterion,
            fal_criterion, device, epoch, modality, gradient_clip,
        )

        # Evaluate
        eval_metrics = evaluate(
            model, obfuscator, test_loader, criterion, device, modality, metric,
        )

        # Step scheduler
        if scheduler is not None:
            if scheduler_name != 'linear_warmup':
                scheduler.step()

        # Combine metrics
        all_metrics = {**train_metrics, **eval_metrics, 'lr': optimizer.param_groups[0]['lr']}
        tracker.update(all_metrics)

        # Track best
        current_metric = eval_metrics.get(f'test_{metric}', eval_metrics.get('test_accuracy', 0))
        if current_metric > best_metric:
            best_metric = current_metric
            best_epoch = epoch
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'obfuscator_state_dict': obfuscator.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_metric': best_metric,
                'config': config,
            }, os.path.join(save_dir, 'best_model.pt'))

        # Print progress
        metric_str = f"test_{metric}: {current_metric:.2f}%"
        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train loss: {train_metrics['train_loss']:.4f} | "
            f"{metric_str} | "
            f"Mask sparsity: {train_metrics['mask_sparsity']:.3f} | "
            f"Best: {best_metric:.2f}% (epoch {best_epoch})"
        )

    # Save final results
    results = {
        'best_metric': best_metric,
        'best_epoch': best_epoch,
        'final_metrics': tracker.summary(),
        'config': config,
    }

    results_path = os.path.join(save_dir, 'results.json')
    # Convert numpy types for JSON serialization
    def convert(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return o

    import numpy as np
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=convert)

    print(f"\nTraining complete. Best {metric}: {best_metric:.2f}% at epoch {best_epoch}")
    print(f"Results saved to: {results_path}")

    return results


# =============================================================================
# Helper: forward through model with pre-computed embeddings
# =============================================================================

def _forward_with_embeddings(
    model: nn.Module,
    embeddings: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Forward pass using pre-computed (obfuscated) embeddings,
    bypassing the model's own embedding layer.
    """
    if hasattr(model, 'lstm'):
        # BiLSTM
        output, (hidden, _) = model.lstm(embeddings)
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
        features = model.hga(hidden_cat)
        features = model.dropout(features)
        return model.fc(features)

    elif hasattr(model, 'convs'):
        # TextCNN
        embedded = embeddings.transpose(1, 2)
        conv_outputs = []
        for conv in model.convs:
            c = conv(embedded)
            c = model.hga(c)
            c = nn.functional.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outputs.append(c)
        features = torch.cat(conv_outputs, dim=1)
        features = model.dropout(features)
        return model.fc(features)

    elif hasattr(model, 'input_proj'):
        # TransEnc
        x = model.input_proj(embeddings)
        seq_len = x.size(1)
        x = x + model.pos_embedding[:, :seq_len, :]
        x = model.pos_drop(x)
        src_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        encoded = model.encoder(x, src_key_padding_mask=src_key_padding_mask)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (encoded * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)
        else:
            pooled = encoded.mean(dim=1)
        features = model.hga_out(pooled)
        return model.fc(features)

    elif hasattr(model, 'bert'):
        # BERT — pass embeddings directly to encoder
        extended_attention_mask = model.bert.get_extended_attention_mask(
            attention_mask, embeddings.shape[:2], embeddings.device
        ) if attention_mask is not None else None

        encoder_output = model.bert.encoder(
            embeddings,
            attention_mask=extended_attention_mask,
        )
        sequence_output = encoder_output.last_hidden_state
        pooled = model.bert.pooler(sequence_output) if model.bert.pooler is not None else sequence_output[:, 0]
        pooled = model.dropout(pooled)
        return model.classifier(pooled)

    elif hasattr(model, 'roberta'):
        # RoBERTa
        extended_attention_mask = model.roberta.get_extended_attention_mask(
            attention_mask, embeddings.shape[:2], embeddings.device
        ) if attention_mask is not None else None

        encoder_output = model.roberta.encoder(
            embeddings,
            attention_mask=extended_attention_mask,
        )
        last_hidden = encoder_output.last_hidden_state
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        else:
            pooled = last_hidden.mean(dim=1)
        pooled = model.dropout(pooled)
        return model.classifier(pooled)

    else:
        raise ValueError(f"Unknown model type: {type(model)}")


def _get_features_with_embeddings(
    model: nn.Module,
    embeddings: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract features using pre-computed embeddings."""
    if hasattr(model, 'lstm'):
        _, (hidden, _) = model.lstm(embeddings)
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return model.hga(hidden_cat)

    elif hasattr(model, 'convs'):
        embedded = embeddings.transpose(1, 2)
        conv_outputs = []
        for conv in model.convs:
            c = model.hga(conv(embedded))
            c = nn.functional.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outputs.append(c)
        return torch.cat(conv_outputs, dim=1)

    elif hasattr(model, 'input_proj'):
        x = model.input_proj(embeddings)
        seq_len = x.size(1)
        x = x + model.pos_embedding[:, :seq_len, :]
        src_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        encoded = model.encoder(x, src_key_padding_mask=src_key_padding_mask)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (encoded * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)
        else:
            pooled = encoded.mean(dim=1)
        return model.hga_out(pooled)

    elif hasattr(model, 'bert'):
        extended_attention_mask = model.bert.get_extended_attention_mask(
            attention_mask, embeddings.shape[:2], embeddings.device
        ) if attention_mask is not None else None
        encoder_output = model.bert.encoder(embeddings, attention_mask=extended_attention_mask)
        return model.bert.pooler(encoder_output.last_hidden_state) if model.bert.pooler is not None else encoder_output.last_hidden_state[:, 0]

    elif hasattr(model, 'roberta'):
        extended_attention_mask = model.roberta.get_extended_attention_mask(
            attention_mask, embeddings.shape[:2], embeddings.device
        ) if attention_mask is not None else None
        encoder_output = model.roberta.encoder(embeddings, attention_mask=extended_attention_mask)
        last_hidden = encoder_output.last_hidden_state
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return last_hidden.mean(dim=1)

    else:
        raise ValueError(f"Unknown model type: {type(model)}")
