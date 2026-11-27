"""
Dataset Audit Script for Dataset A: Urdu Depression Severity Dataset (2024-2025)
Author: Abu Zar Mishwani / Research Assistant
University of Chitral - M.Phil. Computer Science
"""

import os
import re
import json
import hashlib
from collections import Counter
import pandas as pd
import numpy as np

def compute_hash(text):
    if not isinstance(text, str):
        return ""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

def jaccard_similarity(set1, set2):
    if not set1 or not set2:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def run_audit(data_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    raw_files = [f for f in os.listdir(data_dir) if f.endswith(('.csv', '.xlsx', '.parquet', '.json'))]
    
    if not raw_files:
        raise FileNotFoundError(f"No dataset files found in {data_dir}")
        
    print(f"Found dataset files: {raw_files}")
    
    audit_results = {}
    
    for filename in raw_files:
        file_path = os.path.join(data_dir, filename)
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"\n--- Auditing file: {filename} ({file_size_mb:.2f} MB) ---")
        
        # Load dataset
        if filename.endswith('.csv'):
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='latin1')
        elif filename.endswith('.xlsx'):
            df = pd.read_excel(file_path)
        else:
            continue
            
        n_rows, n_cols = df.shape
        print(f"Dimensions: {n_rows} rows, {n_cols} columns")
        print(f"Columns: {list(df.columns)}")
        
        # 1. Missing Values
        missing_counts = df.isnull().sum().to_dict()
        empty_str_counts = {}
        for col in df.columns:
            if df[col].dtype == object:
                empty_str_counts[col] = int((df[col].astype(str).str.strip() == "").sum())
            else:
                empty_str_counts[col] = 0
                
        # 2. Identify text and label columns
        col_names_lower = [c.lower() for c in df.columns]
        
        # Heuristics for script columns
        urdu_col = None
        roman_col = None
        english_col = None
        label_col = None
        verified_col = None
        
        for c in df.columns:
            cl = c.lower()
            if "urdu" in cl and "roman" not in cl:
                urdu_col = c
            elif "roman" in cl:
                roman_col = c
            elif "eng" in cl:
                english_col = c
            elif any(k in cl for k in ["label", "severity", "class", "target"]):
                label_col = c
            elif any(k in cl for k in ["verif", "expert", "human", "status"]):
                verified_col = c
                
        col_mapping = {
            "urdu_column": urdu_col,
            "roman_urdu_column": roman_col,
            "english_column": english_col,
            "label_column": label_col,
            "verified_column": verified_col
        }
        print(f"Detected Column Mapping: {col_mapping}")
        
        # 3. Label Distribution
        label_dist = {}
        if label_col and label_col in df.columns:
            label_series = df[label_col].astype(str).str.strip()
            label_counts = label_series.value_counts().to_dict()
            label_dist = {
                "raw_counts": {k: int(v) for k, v in label_counts.items()},
                "proportions": {k: float(v / n_rows) for k, v in label_counts.items()}
            }
            print(f"Label Distribution:\n{json.dumps(label_dist['raw_counts'], indent=2)}")
            
        # 4. Human Verification Audit
        verification_stats = {}
        if verified_col and verified_col in df.columns:
            ver_counts = df[verified_col].value_counts().to_dict()
            verification_stats = {
                "counts": {str(k): int(v) for k, v in ver_counts.items()},
                "proportion_verified": float(ver_counts.get(True, 0) + ver_counts.get(1, 0) + ver_counts.get("Yes", 0) + ver_counts.get("yes", 0)) / n_rows
            }
            print(f"Verification Stats: {verification_stats}")
        else:
            print("No dedicated verification column detected.")
            
        # 5. Exact Duplicate Analysis
        duplicate_stats = {
            "full_row_duplicates": int(df.duplicated().sum())
        }
        for script_name, c_name in [("urdu", urdu_col), ("roman_urdu", roman_col), ("english", english_col)]:
            if c_name and c_name in df.columns:
                dup_count = int(df[c_name].astype(str).str.strip().duplicated().sum())
                duplicate_stats[f"{script_name}_text_duplicates"] = dup_count
                
        print(f"Duplicate Statistics: {duplicate_stats}")
        
        # 6. Cross-Script Alignment Checks
        alignment_stats = {}
        if urdu_col and roman_col:
            urdu_lens = df[urdu_col].astype(str).str.len()
            roman_lens = df[roman_col].astype(str).str.len()
            corr = float(urdu_lens.corr(roman_lens))
            zero_urdu = int((urdu_lens == 0).sum())
            zero_roman = int((roman_lens == 0).sum())
            
            alignment_stats = {
                "char_length_pearson_correlation": corr,
                "zero_length_urdu_records": zero_urdu,
                "zero_length_roman_records": zero_roman,
                "mean_urdu_char_length": float(urdu_lens.mean()),
                "mean_roman_char_length": float(roman_lens.mean())
            }
            print(f"Cross-Script Alignment Stats: {alignment_stats}")
            
        # 7. Near Duplicate / Template Analysis (Sampling-based for speed)
        near_dup_count = 0
        if roman_col:
            sample_texts = df[roman_col].astype(str).str.lower().tolist()
            token_sets = [set(re.findall(r'\w+', t)) for t in sample_texts[:1000]]
            high_similarity_pairs = 0
            for i in range(min(500, len(token_sets))):
                for j in range(i + 1, min(500, len(token_sets))):
                    if jaccard_similarity(token_sets[i], token_sets[j]) > 0.85:
                        high_similarity_pairs += 1
            near_dup_count = high_similarity_pairs
            
        # 8. Text Artifact & Shortcut Detection
        artifact_stats = {}
        if roman_col:
            r_series = df[roman_col].astype(str)
            urls = int(r_series.str.contains(r'http[s]?://', regex=True).sum())
            handles = int(r_series.str.contains(r'@\w+', regex=True).sum())
            hashtags = int(r_series.str.contains(r'#\w+', regex=True).sum())
            artifact_stats = {
                "records_with_urls": urls,
                "records_with_user_handles": handles,
                "records_with_hashtags": hashtags
            }
            print(f"Artifact Statistics: {artifact_stats}")
            
        file_summary = {
            "filename": filename,
            "file_size_mb": file_size_mb,
            "num_rows": n_rows,
            "num_cols": n_cols,
            "column_names": list(df.columns),
            "column_mapping": col_mapping,
            "missing_values": missing_counts,
            "empty_strings": empty_str_counts,
            "label_distribution": label_dist,
            "verification_statistics": verification_stats,
            "duplicate_statistics": duplicate_stats,
            "cross_script_alignment": alignment_stats,
            "near_duplicate_sample_pairs": near_dup_count,
            "artifact_statistics": artifact_stats
        }
        audit_results[filename] = file_summary

    report_path = os.path.join(output_dir, "dataset_a_audit_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2, ensure_ascii=False)
        
    print(f"\nAudit complete. Detailed report saved to: {report_path}")
    return audit_results

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    raw_dir = os.path.join(base_dir, "data", "raw")
    out_dir = os.path.join(base_dir, "data", "audit")
    run_audit(raw_dir, out_dir)

