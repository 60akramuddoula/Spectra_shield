"""
SpectraShield — Attack Metrics Utilities

Shared metrics for privacy attack evaluation:
  - BLEU score (lower = better privacy)
  - BERTScore (lower = better privacy)
  - PII Recovery rate (lower = better privacy)

These match PeriNet's Table 5 and Table 6 metrics exactly.

Author: SpectraShield Team (ICDM 2026)
"""

import re
import torch
import numpy as np
from collections import Counter
from typing import List, Tuple, Optional


# =============================================================================
# BLEU Score (n-gram precision based)
# =============================================================================

def compute_bleu(
    references: List[str],
    hypotheses: List[str],
    max_n: int = 4,
) -> float:
    """
    Compute corpus-level BLEU score.

    A standard machine-translation metric repurposed here for measuring
    how well an attacker can reconstruct the original text from obfuscated
    embeddings. Lower BLEU = better privacy.

    Args:
        references: list of original texts
        hypotheses: list of reconstructed texts (from attacker)
        max_n: maximum n-gram order

    Returns:
        BLEU score in [0, 100]
    """
    if len(references) == 0 or len(hypotheses) == 0:
        return 0.0

    precisions = []
    bp_r = 0  # total reference length
    bp_c = 0  # total hypothesis length

    for n in range(1, max_n + 1):
        match_count = 0
        total_count = 0

        for ref, hyp in zip(references, hypotheses):
            ref_tokens = ref.lower().split()
            hyp_tokens = hyp.lower().split()

            if n == 1:
                bp_r += len(ref_tokens)
                bp_c += len(hyp_tokens)

            # Get n-grams
            ref_ngrams = _get_ngrams(ref_tokens, n)
            hyp_ngrams = _get_ngrams(hyp_tokens, n)

            # Clipped counts
            for ngram, count in hyp_ngrams.items():
                match_count += min(count, ref_ngrams.get(ngram, 0))
            total_count += max(len(hyp_tokens) - n + 1, 0)

        if total_count == 0:
            precisions.append(0.0)
        else:
            precisions.append(match_count / total_count)

    # Geometric mean of precisions
    if any(p == 0 for p in precisions):
        bleu = 0.0
    else:
        log_avg = sum(np.log(p) for p in precisions) / max_n
        bleu = np.exp(log_avg)

    # Brevity penalty
    if bp_c == 0:
        bp = 0.0
    elif bp_c >= bp_r:
        bp = 1.0
    else:
        bp = np.exp(1 - bp_r / bp_c)

    return round(bleu * bp * 100, 1)


def _get_ngrams(tokens: List[str], n: int) -> Counter:
    """Extract n-gram counts from token list."""
    ngrams = Counter()
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i + n])
        ngrams[ngram] += 1
    return ngrams


# =============================================================================
# BERTScore (cosine similarity of contextual embeddings)
# =============================================================================

@torch.no_grad()
def compute_bertscore(
    references: List[str],
    hypotheses: List[str],
    model_name: str = "bert-base-uncased",
    device: Optional[torch.device] = None,
    batch_size: int = 16,
) -> float:
    """
    Compute BERTScore (F1) between reference and hypothesis texts.

    Uses BERT embeddings to compute token-level cosine similarity.
    Lower BERTScore = better privacy (harder to reconstruct).

    Args:
        references: original texts
        hypotheses: reconstructed texts
        model_name: BERT model for embeddings
        device: computation device
        batch_size: batch size for encoding

    Returns:
        Mean BERTScore F1 in [0, 1]
    """
    if len(references) == 0 or len(hypotheses) == 0:
        return 0.0

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    from transformers import AutoTokenizer, AutoModel

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_f1_scores = []

    for i in range(0, len(references), batch_size):
        batch_refs = references[i:i + batch_size]
        batch_hyps = hypotheses[i:i + batch_size]

        # Encode references
        ref_enc = tokenizer(
            batch_refs, padding=True, truncation=True,
            max_length=128, return_tensors='pt'
        ).to(device)
        ref_out = model(**ref_enc).last_hidden_state  # (B, L_r, H)

        # Encode hypotheses
        hyp_enc = tokenizer(
            batch_hyps, padding=True, truncation=True,
            max_length=128, return_tensors='pt'
        ).to(device)
        hyp_out = model(**hyp_enc).last_hidden_state  # (B, L_h, H)

        # Compute token-level cosine similarity
        for b in range(len(batch_refs)):
            ref_emb = ref_out[b]  # (L_r, H)
            hyp_emb = hyp_out[b]  # (L_h, H)

            # Normalize
            ref_norm = ref_emb / ref_emb.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            hyp_norm = hyp_emb / hyp_emb.norm(dim=-1, keepdim=True).clamp(min=1e-9)

            # Similarity matrix
            sim_matrix = torch.matmul(ref_norm, hyp_norm.t())  # (L_r, L_h)

            # Precision: max similarity for each hypothesis token
            precision = sim_matrix.max(dim=0).values.mean().item()
            # Recall: max similarity for each reference token
            recall = sim_matrix.max(dim=1).values.mean().item()

            # F1
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
            all_f1_scores.append(f1)

    return round(float(np.mean(all_f1_scores)), 2)


# =============================================================================
# PII Recovery Rate
# =============================================================================

def compute_pii_recovery(
    references: List[str],
    hypotheses: List[str],
) -> float:
    """
    Compute PII (Personally Identifiable Information) recovery rate.

    Measures what fraction of PII entities in the original text appear
    in the reconstructed text. For financial text (FiQA), PII includes:
    - Numbers (financial figures, percentages, dates)
    - Proper nouns / company names (capitalized words)
    - Ticker symbols (all-caps short words)

    Lower recovery = better privacy.

    Args:
        references: original texts
        hypotheses: reconstructed texts

    Returns:
        PII recovery rate as percentage (0-100)
    """
    if len(references) == 0:
        return 0.0

    total_pii = 0
    recovered_pii = 0

    for ref, hyp in zip(references, hypotheses):
        ref_entities = _extract_pii(ref)
        hyp_text_lower = hyp.lower()

        total_pii += len(ref_entities)

        for entity in ref_entities:
            if entity.lower() in hyp_text_lower:
                recovered_pii += 1

    if total_pii == 0:
        return 0.0

    return round(100.0 * recovered_pii / total_pii, 1)


def _extract_pii(text: str) -> List[str]:
    """
    Extract PII entities from financial text.

    Targets:
    - Numbers: monetary values, percentages, dates
    - Named entities: company names, proper nouns
    - Tickers: all-caps short tokens
    """
    entities = []

    # Numbers (including decimals, percentages, currency)
    numbers = re.findall(r'\$?[\d]+[,.]?[\d]*%?', text)
    entities.extend(numbers)

    # Capitalized words (potential proper nouns / company names)
    # Exclude common sentence-start words
    common_starts = {'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'is', 'it',
                     'this', 'that', 'we', 'they', 'he', 'she', 'i'}
    words = text.split()
    for i, word in enumerate(words):
        clean = re.sub(r'[^\w]', '', word)
        if clean and clean[0].isupper() and clean.lower() not in common_starts:
            if i > 0:  # Skip first word (often capitalized regardless)
                entities.append(clean)
            elif len(clean) <= 5 and clean.isupper():  # Ticker symbols
                entities.append(clean)

    # Ticker-like symbols (e.g., AAPL, MSFT)
    tickers = re.findall(r'\b[A-Z]{2,5}\b', text)
    entities.extend(tickers)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for e in entities:
        if e not in seen:
            seen.add(e)
            unique.append(e)

    return unique
