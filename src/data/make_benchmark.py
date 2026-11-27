"""
Build Cross-Script Parallel Benchmark for Reliable Mental Health Screening
Converts cleaned Dataset C into a trilingual-aligned, leak-free partitioned benchmark:
Train (60%), Calibration (20%), Test (20%)
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.tokenization.transliterator import RomanToUrduTransliterator

def build_benchmark(input_csv, output_benchmark_csv, random_seed=42):
    print(f"\n--- Loading cleaned dataset from: {input_csv} ---")
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} records.")
    
    # Initialize Transliterator
    transliterator = RomanToUrduTransliterator()
    
    print("\nGenerating parallel Native Urdu text for all records...")
    df['text_urdu'] = [transliterator.transliterate_text(t) for t in df['text_roman']]
    
    # Verify alignment
    print("Alignment check: Mean Roman length:", df['text_roman'].str.len().mean(),
          "| Mean Urdu length:", df['text_urdu'].str.len().mean())
    
    # Stratified Split into Train (60%), Calibration (20%), Test (20%)
    print(f"\nPerforming stratified leak-free split (Random Seed = {random_seed})...")
    
    # Step 1: Split into Train (60%) and Temp (40%)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=random_seed)
    train_idx, temp_idx = next(sss1.split(df, df['label_id']))
    
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()
    
    # Step 2: Split Temp into Calibration (50% of 40% = 20%) and Test (50% of 40% = 20%)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=random_seed)
    cal_idx, test_idx = next(sss2.split(temp_df, temp_df['label_id']))
    
    cal_df = temp_df.iloc[cal_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    
    train_df['split'] = 'train'
    cal_df['split'] = 'calibration'
    test_df['split'] = 'test'
    
    benchmark_df = pd.concat([train_df, cal_df, test_df], ignore_index=True)
    
    # Save combined benchmark
    os.makedirs(os.path.dirname(output_benchmark_csv), exist_ok=True)
    benchmark_df.to_csv(output_benchmark_csv, index=False, encoding='utf-8')
    print(f"Saved complete benchmark to: {output_benchmark_csv}")
    
    # Save individual split files
    out_dir = os.path.dirname(output_benchmark_csv)
    train_df.to_csv(os.path.join(out_dir, "benchmark_train.csv"), index=False, encoding='utf-8')
    cal_df.to_csv(os.path.join(out_dir, "benchmark_calibration.csv"), index=False, encoding='utf-8')
    test_df.to_csv(os.path.join(out_dir, "benchmark_test.csv"), index=False, encoding='utf-8')
    
    # Print Split Summary
    print("\n=== BENCHMARK SPLIT SUMMARY ===")
    summary = benchmark_df.groupby(['split', 'label_name'])['post_id'].count().unstack().fillna(0)
    print(summary)
    print("\nTotal by Split:")
    print(benchmark_df['split'].value_counts())
    
    return benchmark_df

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    clean_c = os.path.join(base_dir, "data", "processed", "dataset_c_cleaned.csv")
    out_bm = os.path.join(base_dir, "data", "processed", "parallel_benchmark_dataset_c.csv")
    build_benchmark(clean_c, out_bm, random_seed=42)

