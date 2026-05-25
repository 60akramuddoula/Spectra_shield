"""
SpectraShield — Inverse Mapping Model Attack (Table 6)

Implements the adversarial attack from PeriNet's Table 6:
  "Model inversion attack results under Inverse Mapping Model Attack
   in text modality."

Attack methodology:
  1. The adversary trains a lightweight neural decoder to map
     obfuscated embeddings → original text tokens
  2. The decoder is trained on pairs of (obfuscated_embedding, original_tokens)
     from a subset of the training data
  3. At test time, the adversary uses this decoder on unseen obfuscated
     embeddings to reconstruct the original text
  4. Measures: BLEU ↓, BERTScore ↓, PII Recovery (%) ↓

This is a STRONGER attack than NND because the adversary actively
trains a model to undo the obfuscation.

For SpectraShield, this attack should still perform poorly because:
- FPO obfuscates in a learned spectral subspace that's hard to invert
- The Cayley-parametrized orthogonal basis is unknown to the adversary
- The frequency mask concentrates noise on privacy-critical dimensions

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Optional
from tqdm import tqdm

from .attack_metrics import compute_bleu, compute_bertscore, compute_pii_recovery


class InverseDecoder(nn.Module):
    """
    Lightweight decoder for the inverse mapping attack.

    Architecture: Linear → ReLU → LSTM → Linear → Vocab
    Maps sentence-level obfuscated embeddings to token sequences.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        vocab_size: int = 30000,
        max_length: int = 64,
        num_layers: int = 1,
    ):
        super().__init__()
        self.max_length = max_length
        self.hidden_dim = hidden_dim

        # Project embedding to decoder hidden state
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # LSTM decoder
        self.decoder_lstm = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        # Output projection to vocabulary
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, embedding: torch.Tensor, target_length: int = None) -> torch.Tensor:
        """
        Decode obfuscated embedding to token logits.

        Args:
            embedding: sentence-level embedding, shape (B, D)
            target_length: length of output sequence

        Returns:
            logits: shape (B, L, vocab_size)
        """
        if target_length is None:
            target_length = self.max_length

        B = embedding.size(0)

        # Project to hidden state
        h = self.input_proj(embedding)  # (B, hidden_dim)

        # Repeat as input for each time step
        decoder_input = h.unsqueeze(1).expand(-1, target_length, -1)  # (B, L, hidden_dim)

        # Initialize LSTM hidden state
        h0 = h.unsqueeze(0)  # (1, B, hidden_dim)
        c0 = torch.zeros_like(h0)

        # Decode
        output, _ = self.decoder_lstm(decoder_input, (h0, c0))  # (B, L, hidden_dim)

        # Project to vocabulary
        logits = self.output_proj(output)  # (B, L, vocab_size)

        return logits


class InverseMappingModelAttack:
    """
    Inverse Mapping Model Attack for text modality.

    The adversary trains a neural decoder to reconstruct original text
    from obfuscated embeddings. This is a stronger attack than NND
    because it actively learns the inverse of the obfuscation.
    """

    def __init__(
        self,
        model: nn.Module,
        obfuscator: nn.Module,
        device: torch.device,
        vocab_or_tokenizer=None,
    ):
        """
        Args:
            model: the text backbone model
            obfuscator: the TextFPO obfuscator
            device: computation device
            vocab_or_tokenizer: vocabulary (SimpleVocab) or HuggingFace tokenizer
        """
        self.model = model
        self.obfuscator = obfuscator
        self.device = device
        self.vocab_or_tokenizer = vocab_or_tokenizer
        self.decoder = None

    def train_decoder(
        self,
        dataloader: torch.utils.data.DataLoader,
        epochs: int = 10,
        lr: float = 0.001,
        max_length: int = 64,
        max_train_samples: int = 2000,
    ):
        """
        Train the inverse mapping decoder.

        The adversary uses training data to learn the mapping from
        obfuscated embeddings to original tokens.

        Args:
            dataloader: training data loader
            epochs: number of training epochs for the decoder
            lr: learning rate for decoder training
            max_length: maximum decoded sequence length
            max_train_samples: max samples for decoder training
        """
        self.model.eval()
        self.obfuscator.eval()

        # Step 1: Collect (obfuscated_embedding, original_tokens) pairs
        print("  Collecting obfuscated embeddings for decoder training...")
        all_embeddings = []
        all_targets = []

        with torch.no_grad():
            sample_count = 0
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_size = input_ids.size(0)

                # Get raw embeddings
                if hasattr(self.model, 'embedding'):
                    raw_emb = self.model.embedding(input_ids)
                elif hasattr(self.model, 'bert'):
                    raw_emb = self.model.bert.embeddings(input_ids)
                elif hasattr(self.model, 'roberta'):
                    raw_emb = self.model.roberta.embeddings(input_ids)
                else:
                    continue

                # Obfuscate
                obf_emb = self.obfuscator(raw_emb)

                # Mean pool to sentence-level
                if attention_mask is not None:
                    mask = attention_mask.unsqueeze(-1).float()
                    sent_emb = (obf_emb * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                else:
                    sent_emb = obf_emb.mean(dim=1)

                all_embeddings.append(sent_emb.cpu())

                # Truncate target tokens
                truncated = input_ids[:, :max_length]
                if truncated.size(1) < max_length:
                    pad = torch.zeros(batch_size, max_length - truncated.size(1),
                                      dtype=torch.long, device='cpu')
                    truncated = torch.cat([truncated.cpu(), pad], dim=1)
                else:
                    truncated = truncated.cpu()
                all_targets.append(truncated)

                sample_count += batch_size
                if sample_count >= max_train_samples:
                    break

        train_embeddings = torch.cat(all_embeddings, dim=0)[:max_train_samples]
        train_targets = torch.cat(all_targets, dim=0)[:max_train_samples]

        embed_dim = train_embeddings.size(-1)

        # Determine vocab size
        if hasattr(self.vocab_or_tokenizer, 'vocab_size'):
            vocab_size = self.vocab_or_tokenizer.vocab_size
        elif hasattr(self.vocab_or_tokenizer, '__len__'):
            vocab_size = len(self.vocab_or_tokenizer)
        else:
            vocab_size = int(train_targets.max().item()) + 1

        print(f"  Training inverse decoder: {len(train_embeddings)} samples, "
              f"embed_dim={embed_dim}, vocab_size={vocab_size}")

        # Step 2: Train the decoder
        self.decoder = InverseDecoder(
            input_dim=embed_dim,
            hidden_dim=256,
            vocab_size=vocab_size,
            max_length=max_length,
        ).to(self.device)

        optimizer = optim.Adam(self.decoder.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding

        dataset = torch.utils.data.TensorDataset(train_embeddings, train_targets)
        decoder_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        self.decoder.train()
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for emb_batch, target_batch in decoder_loader:
                emb_batch = emb_batch.to(self.device)
                target_batch = target_batch.to(self.device)

                logits = self.decoder(emb_batch, target_length=max_length)
                # logits: (B, L, V), target: (B, L)
                loss = criterion(logits.reshape(-1, logits.size(-1)), target_batch.reshape(-1))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if epoch % 5 == 0 or epoch == 1:
                print(f"    Decoder epoch {epoch}/{epochs}: loss={total_loss / len(decoder_loader):.4f}")

        print("  Decoder training complete.")

    @torch.no_grad()
    def attack(
        self,
        dataloader: torch.utils.data.DataLoader,
        texts: List[str],
        max_samples: int = 500,
        max_length: int = 64,
        compute_bert_score: bool = True,
    ) -> Dict[str, float]:
        """
        Execute the inverse mapping model attack.

        Args:
            dataloader: test data loader
            texts: original test texts
            max_samples: max samples to attack
            max_length: max decoded sequence length
            compute_bert_score: whether to compute BERTScore

        Returns:
            Dictionary with BLEU, BERTScore, PII Recovery metrics
        """
        if self.decoder is None:
            raise ValueError("Decoder not trained. Call train_decoder() first.")

        self.model.eval()
        self.obfuscator.eval()
        self.decoder.eval()

        original_texts = []
        decoded_texts = []
        text_idx = 0

        print("  Running Inverse Mapping Model Attack...")

        for batch in tqdm(dataloader, desc="  IMA Attack", leave=False):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            batch_size = input_ids.size(0)

            # Get obfuscated embeddings
            if hasattr(self.model, 'embedding'):
                raw_emb = self.model.embedding(input_ids)
            elif hasattr(self.model, 'bert'):
                raw_emb = self.model.bert.embeddings(input_ids)
            elif hasattr(self.model, 'roberta'):
                raw_emb = self.model.roberta.embeddings(input_ids)
            else:
                text_idx += batch_size
                continue

            obf_emb = self.obfuscator(raw_emb)

            # Mean pool
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                sent_emb = (obf_emb * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            else:
                sent_emb = obf_emb.mean(dim=1)

            # Decode
            logits = self.decoder(sent_emb, target_length=max_length)
            pred_tokens = logits.argmax(dim=-1)  # (B, L)

            # Convert tokens to text
            for j in range(batch_size):
                idx = text_idx + j
                if idx < len(texts):
                    original_texts.append(texts[idx])
                    token_ids = pred_tokens[j].cpu().tolist()
                    decoded_text = self._decode_tokens(token_ids)
                    decoded_texts.append(decoded_text)

            text_idx += batch_size
            if text_idx >= max_samples:
                break

        # Trim to same length
        min_len = min(len(original_texts), len(decoded_texts))
        original_texts = original_texts[:min_len]
        decoded_texts = decoded_texts[:min_len]

        # Compute metrics
        bleu = compute_bleu(original_texts, decoded_texts)
        pii_recovery = compute_pii_recovery(original_texts, decoded_texts)

        results = {
            'bleu': bleu,
            'pii_recovery': pii_recovery,
            'num_samples': min_len,
        }

        if compute_bert_score:
            try:
                bert_score = compute_bertscore(
                    original_texts, decoded_texts, device=self.device
                )
                results['bertscore'] = bert_score
            except Exception as e:
                print(f"  Warning: BERTScore computation failed: {e}")
                results['bertscore'] = 0.0
        else:
            results['bertscore'] = 0.0

        print(f"  IMA Attack Results: BLEU={results['bleu']}, "
              f"BERTScore={results['bertscore']}, "
              f"PII Recovery={results['pii_recovery']}%")

        return results

    def _decode_tokens(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text string."""
        # Filter out padding (0) and special tokens
        token_ids = [t for t in token_ids if t > 0]

        if self.vocab_or_tokenizer is None:
            return " ".join(str(t) for t in token_ids)

        if hasattr(self.vocab_or_tokenizer, 'decode'):
            # HuggingFace tokenizer
            try:
                text = self.vocab_or_tokenizer.decode(token_ids, skip_special_tokens=True)
                return text
            except Exception:
                return " ".join(str(t) for t in token_ids)
        elif hasattr(self.vocab_or_tokenizer, 'idx2word'):
            # SimpleVocab
            words = []
            for t in token_ids:
                word = self.vocab_or_tokenizer.idx2word.get(t, '<unk>')
                if word not in ('<pad>', '<unk>'):
                    words.append(word)
            return " ".join(words)
        else:
            return " ".join(str(t) for t in token_ids)
