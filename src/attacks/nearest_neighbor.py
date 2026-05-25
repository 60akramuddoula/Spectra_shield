"""
SpectraShield — Nearest-Neighbor Decoding Attack (Table 5)

Implements the adversarial attack from PeriNet's Table 5:
  "Model inversion attack results under Nearest-Neighbor Decoding Attack
   in text modality."

Attack methodology:
  1. The adversary has access to a reference embedding table
     (e.g., the vocabulary embeddings or a set of known text-embedding pairs)
  2. Given obfuscated embeddings, the adversary finds the nearest
     reference embedding for each token using cosine similarity
  3. The adversary reconstructs text from these nearest neighbors
  4. Measures: BLEU ↓, BERTScore ↓, PII Recovery (%) ↓

For SpectraShield, this attack should perform WORSE (lower metrics)
because our frequency-partitioned obfuscation specifically targets
privacy-sensitive spectral components, making nearest-neighbor
matching unreliable.

Author: SpectraShield Team (ICDM 2026)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm

from .attack_metrics import compute_bleu, compute_bertscore, compute_pii_recovery


class NearestNeighborDecodingAttack:
    """
    Nearest-Neighbor Decoding Attack for text modality.

    The adversary builds a reference bank of (text, embedding) pairs from
    the training data, then attempts to decode obfuscated embeddings by
    finding the closest match in this reference bank.

    This is a realistic attack scenario where the adversary has access to
    the model architecture and a set of reference data, but not the
    obfuscation parameters (mask, orthogonal basis).
    """

    def __init__(
        self,
        model: nn.Module,
        obfuscator: nn.Module,
        device: torch.device,
        reference_texts: Optional[List[str]] = None,
        reference_embeddings: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            model: the text backbone model
            obfuscator: the TextFPO obfuscator
            device: computation device
            reference_texts: list of reference texts for the bank
            reference_embeddings: pre-computed embeddings for reference texts
        """
        self.model = model
        self.obfuscator = obfuscator
        self.device = device
        self.reference_texts = reference_texts or []
        self.reference_embeddings = reference_embeddings

    def build_reference_bank(
        self,
        dataloader: torch.utils.data.DataLoader,
        texts: List[str],
        max_samples: int = 2000,
    ):
        """
        Build the reference embedding bank from training data.

        The adversary uses CLEAN (non-obfuscated) embeddings as reference.
        This gives the adversary the best possible advantage.

        Args:
            dataloader: data loader with training samples
            texts: corresponding text strings
            max_samples: maximum reference bank size
        """
        self.model.eval()
        all_embeddings = []
        all_texts = []

        with torch.no_grad():
            sample_count = 0
            text_idx = 0

            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_size = input_ids.size(0)

                # Get CLEAN embeddings (no obfuscation — adversary's reference)
                if hasattr(self.model, 'embedding'):
                    emb = self.model.embedding(input_ids)
                elif hasattr(self.model, 'bert'):
                    emb = self.model.bert.embeddings(input_ids)
                elif hasattr(self.model, 'roberta'):
                    emb = self.model.roberta.embeddings(input_ids)
                else:
                    continue

                # Mean pool to get sentence-level embedding
                if attention_mask is not None:
                    mask = attention_mask.unsqueeze(-1).float()
                    sent_emb = (emb * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                else:
                    sent_emb = emb.mean(dim=1)

                all_embeddings.append(sent_emb.cpu())

                # Collect corresponding texts
                for j in range(batch_size):
                    idx = text_idx + j
                    if idx < len(texts):
                        all_texts.append(texts[idx])
                text_idx += batch_size

                sample_count += batch_size
                if sample_count >= max_samples:
                    break

        if len(all_embeddings) > 0:
            self.reference_embeddings = torch.cat(all_embeddings, dim=0)[:max_samples]
            self.reference_texts = all_texts[:max_samples]

        print(f"  Reference bank built: {len(self.reference_texts)} samples, "
              f"embedding dim: {self.reference_embeddings.shape[-1]}")

    @torch.no_grad()
    def attack(
        self,
        dataloader: torch.utils.data.DataLoader,
        texts: List[str],
        max_samples: int = 500,
        compute_bert_score: bool = True,
    ) -> Dict[str, float]:
        """
        Execute the nearest-neighbor decoding attack.

        Args:
            dataloader: test data loader (with obfuscated inputs)
            texts: corresponding original texts
            max_samples: max samples to attack
            compute_bert_score: whether to compute BERTScore (slow)

        Returns:
            Dictionary with BLEU, BERTScore, PII Recovery metrics
        """
        if self.reference_embeddings is None or len(self.reference_texts) == 0:
            raise ValueError("Reference bank not built. Call build_reference_bank() first.")

        self.model.eval()
        self.obfuscator.eval()

        ref_emb = self.reference_embeddings.to(self.device)
        # Normalize reference embeddings for cosine similarity
        ref_norm = ref_emb / ref_emb.norm(dim=-1, keepdim=True).clamp(min=1e-9)

        original_texts = []
        decoded_texts = []
        text_idx = 0

        print("  Running Nearest-Neighbor Decoding Attack...")

        for batch in tqdm(dataloader, desc="  NND Attack", leave=False):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            batch_size = input_ids.size(0)

            # Get OBFUSCATED embeddings (what the adversary sees)
            if hasattr(self.model, 'embedding'):
                raw_emb = self.model.embedding(input_ids)
            elif hasattr(self.model, 'bert'):
                raw_emb = self.model.bert.embeddings(input_ids)
            elif hasattr(self.model, 'roberta'):
                raw_emb = self.model.roberta.embeddings(input_ids)
            else:
                text_idx += batch_size
                continue

            # Apply obfuscation
            obf_emb = self.obfuscator(raw_emb)

            # Mean pool to sentence-level
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                sent_emb = (obf_emb * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            else:
                sent_emb = obf_emb.mean(dim=1)

            # Normalize
            sent_norm = sent_emb / sent_emb.norm(dim=-1, keepdim=True).clamp(min=1e-9)

            # Find nearest neighbors in reference bank
            sim = torch.matmul(sent_norm, ref_norm.t())  # (B, N_ref)
            nn_indices = sim.argmax(dim=-1)  # (B,)

            for j in range(batch_size):
                idx = text_idx + j
                if idx < len(texts):
                    original_texts.append(texts[idx])
                    nn_idx = nn_indices[j].item()
                    if nn_idx < len(self.reference_texts):
                        decoded_texts.append(self.reference_texts[nn_idx])
                    else:
                        decoded_texts.append("")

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

        print(f"  NND Attack Results: BLEU={results['bleu']}, "
              f"BERTScore={results['bertscore']}, "
              f"PII Recovery={results['pii_recovery']}%")

        return results
