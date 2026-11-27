"""
Data Cleaning and Preprocessing Pipeline
Cleans and standardizes Dataset B (Zenodo Urdu Corpus) and Dataset C (IEEE Access Roman Urdu Corpus)
Outputs clean, deduplicated datasets with deterministic IDs and mapped labels to data/processed/
"""

import os
import re
import hashlib
import pandas as pd

def compute_post_id(prefix, text):
    h = hashlib.sha256(text.strip().encode('utf-8')).hexdigest()[:12]
    return f"{prefix}_{h}"

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Normalize multiple whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clean_dataset_c(raw_path, out_path):
    print(f"\n--- Cleaning Dataset C: {raw_path} ---")
    df = pd.read_csv(raw_path)
    print(f"Raw shape: {df.shape}")
    
    # Clean text column
    df['Text'] = df['Text'].apply(clean_text)
    df = df[df['Text'].str.len() > 3].copy()
    
    # Label normalization
    df['Label'] = df['Label'].astype(str).str.strip().str.lower()
    label_map = {
        'non-depression': 0,
        'mild': 1,
        'moderate': 2,
        'severe': 3
    }
    df['label_id'] = df['Label'].map(label_map)
    df = df.dropna(subset=['label_id']).copy()
    df['label_id'] = df['label_id'].astype(int)
    
    # Deduplication by unique text
    initial_len = len(df)
    df = df.drop_duplicates(subset=['Text']).copy()
    print(f"Deduplicated from {initial_len} to {len(df)} unique records")
    
    # Add deterministic post_id
    df['post_id'] = [compute_post_id('c', t) for t in df['Text']]
    
    # Rearrange columns
    df = df[['post_id', 'Text', 'Label', 'label_id']].rename(columns={'Text': 'text_roman', 'Label': 'label_name'})
    
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False, encoding='utf-8')
    print(f"Saved cleaned Dataset C to: {out_path}")
    print("Class distribution:")
    print(df['label_name'].value_counts())
    return df

def clean_dataset_b(raw_path, out_path):
    print(f"\n--- Cleaning Dataset B: {raw_path} ---")
    df = pd.read_csv(raw_path)
    print(f"Raw shape: {df.shape}")
    
    df['urdu_tweet'] = df['urdu_tweet'].apply(clean_text)
    df = df[df['urdu_tweet'].str.len() > 3].copy()
    
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    label_map = {
        'normal': 0,
        'anxiety': 1,
        'depressed': 2
    }
    df['label_id'] = df['label'].map(label_map)
    df = df.dropna(subset=['label_id']).copy()
    df['label_id'] = df['label_id'].astype(int)
    
    initial_len = len(df)
    df = df.drop_duplicates(subset=['urdu_tweet']).copy()
    print(f"Deduplicated from {initial_len} to {len(df)} unique records")
    
    df['post_id'] = [compute_post_id('b', t) for t in df['urdu_tweet']]
    
    df = df[['post_id', 'urdu_tweet', 'label', 'label_id']].rename(columns={'urdu_tweet': 'text_urdu', 'label': 'label_name'})
    
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False, encoding='utf-8')
    print(f"Saved cleaned Dataset B to: {out_path}")
    print("Class distribution:")
    print(df['label_name'].value_counts())
    return df

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    raw_dir = os.path.join(base_dir, "data", "raw")
    proc_dir = os.path.join(base_dir, "data", "processed")
    
    c_raw = os.path.join(raw_dir, "dataset_c_roman_urdu_depression.csv")
    c_out = os.path.join(proc_dir, "dataset_c_cleaned.csv")
    clean_dataset_c(c_raw, c_out)
    
    b_raw = os.path.join(raw_dir, "dataset_b_urdu_mental_health.csv")
    b_out = os.path.join(proc_dir, "dataset_b_cleaned.csv")
    clean_dataset_b(b_raw, b_out)

