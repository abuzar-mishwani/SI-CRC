"""
Orthographic and Tokenization Feature Extraction Engine
Extracts quantifiable structural, orthographic, and subword fragmentation features
from Native Urdu and Roman Urdu text for density-ratio estimation and SI-CRC deconfounding.
"""

import math
import collections
from typing import Dict, List, Any
import numpy as np
import pandas as pd

def compute_entropy(text: str) -> float:
    """Shannon entropy of character distribution."""
    if not text:
        return 0.0
    counts = collections.Counter(text)
    total = len(text)
    ent = 0.0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)
    return float(ent)

def extract_orthographic_features(text: str, tokenizer: Any = None) -> Dict[str, float]:
    """
    Extracts 8 orthographic and tokenization metrics for a single text instance.
    """
    clean_text = str(text).strip()
    words = clean_text.split()
    num_words = max(1, len(words))
    char_len = len(clean_text)
    
    # Non-ASCII ratio (distinguishes Perso-Arabic from Roman script)
    non_ascii_chars = sum(1 for c in clean_text if ord(c) > 127)
    non_ascii_ratio = non_ascii_chars / max(1, char_len)
    
    # Subword tokenization metrics
    if tokenizer is not None:
        tokens = tokenizer.tokenize(clean_text)
        num_tokens = max(1, len(tokens))
        frag_ratio = num_tokens / num_words
        
        # Subword entropy
        tok_counts = collections.Counter(tokens)
        subword_entropy = 0.0
        for cnt in tok_counts.values():
            p = cnt / num_tokens
            subword_entropy -= p * math.log2(p)
    else:
        num_tokens = num_words
        frag_ratio = 1.0
        subword_entropy = 0.0
        
    avg_word_length = char_len / num_words
    char_entropy = compute_entropy(clean_text)
    
    return {
        "char_len": float(char_len),
        "num_words": float(num_words),
        "num_tokens": float(num_tokens),
        "fragmentation_ratio": float(frag_ratio),
        "avg_word_len": float(avg_word_length),
        "non_ascii_ratio": float(non_ascii_ratio),
        "char_entropy": float(char_entropy),
        "subword_entropy": float(subword_entropy)
    }

def extract_feature_matrix(texts: List[str], tokenizer: Any = None, include_script_indicator: bool = False) -> np.ndarray:
    """
    Builds a normalized 2D feature matrix (N x D) for density-ratio estimation.
    Excludes non_ascii_ratio by default to prevent trivial domain separation.
    """
    rows = [extract_orthographic_features(t, tokenizer) for t in texts]
    df_feat = pd.DataFrame(rows)
    if not include_script_indicator and "non_ascii_ratio" in df_feat.columns:
        df_feat = df_feat.drop(columns=["non_ascii_ratio"])
    return df_feat.values

