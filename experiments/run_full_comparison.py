"""
Comparative Benchmark Script: Standard CRC vs. Weighted Non-Exchangeable CRC vs. SI-CRC
Evaluates empirical FNR risk control, violation rates, and prediction set sizes
across alpha levels [0.05, 0.10, 0.15] on the identical benchmark splits.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.calibration.crc import StandardCRC
from src.calibration.weighted_crc import WeightedNonExchangeableCRC
from src.calibration.si_crc import ScriptInvariantCRC
from src.tokenization.orthographic_features import extract_feature_matrix

def run_comparative_experiment(
    prob_dir: str,
    alpha_levels: List[float] = [0.05, 0.10, 0.15],
    trials: int = 100,
    seed: int = 42
) -> Dict:
    np.random.seed(seed)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # 1. Load Data
    cal_path = os.path.join(base_dir, "data", "processed", "benchmark_calibration.csv")
    test_path = os.path.join(base_dir, "data", "processed", "benchmark_test.csv")
    df_cal = pd.read_csv(cal_path)
    df_test = pd.read_csv(test_path)
    
    cal_labels = np.load(os.path.join(prob_dir, "cal_labels.npy"))
    test_labels = np.load(os.path.join(prob_dir, "test_labels.npy"))
    cal_probs_in = np.load(os.path.join(prob_dir, "cal_probs_in_script.npy"))
    test_probs_in = np.load(os.path.join(prob_dir, "test_probs_in_script.npy"))
    test_probs_cross = np.load(os.path.join(prob_dir, "test_probs_cross_script.npy"))
    
    # 2. Extract Orthographic Features & Fragmentation
    # Calibration is in-script (source script); Test is cross-script (target script)
    # Check if model was trained on roman or urdu from directory name
    is_source_roman = "roman" in os.path.basename(prob_dir)
    source_col = "text_roman" if is_source_roman else "text_urdu"
    target_col = "text_urdu" if is_source_roman else "text_roman"
    
    print(f"Extracting orthographic features: Source='{source_col}', Target='{target_col}'...")
    feat_cal = extract_feature_matrix(df_cal[source_col].tolist())
    feat_test = extract_feature_matrix(df_test[target_col].tolist())
    
    # Fragmentation proxy
    frags_cal = np.array([len(str(t).strip()) / max(1, len(str(t).strip().split())) for t in df_cal[source_col]])
    frags_test = np.array([len(str(t).strip()) / max(1, len(str(t).strip().split())) for t in df_test[target_col]])
    
    # Estimate density weights
    w_model = WeightedNonExchangeableCRC(loss_type="conditional_fnr")
    weights = w_model.fit_density_ratio(feat_cal, feat_test)
    ess = w_model.ess
    print(f"Estimated density weights: Mean={np.mean(weights):.3f}, Max={np.max(weights):.3f}, ESS={ess:.1f} / {len(weights)}")
    
    results = {
        "model_dir": prob_dir,
        "source_script": source_col.replace("text_", ""),
        "target_script": target_col.replace("text_", ""),
        "effective_sample_size": float(ess),
        "experiments": {}
    }
    
    for alpha in alpha_levels:
        alpha_str = f"alpha_{alpha:.2f}"
        print(f"\n{'='*20} Evaluating Alpha = {alpha:.2%} {'='*20}")
        
        # Method 1: Standard CRC (In-Script Baseline)
        crc_in = StandardCRC(loss_type="conditional_fnr")
        lam_std_in = crc_in.calibrate(cal_probs_in, cal_labels, alpha=alpha)
        res_std_in = crc_in.evaluate(test_probs_in, test_labels, lam=lam_std_in)
        
        # Method 1: Standard CRC (Cross-Script Transfer)
        res_std_cross = crc_in.evaluate(test_probs_cross, test_labels, lam=lam_std_in)
        
        # Method 2: Weighted Non-Exchangeable CRC (Cross-Script Transfer)
        wcrc = WeightedNonExchangeableCRC(loss_type="conditional_fnr")
        lam_weighted = wcrc.calibrate(cal_probs_in, cal_labels, weights, alpha=alpha)
        res_weighted = wcrc.evaluate(test_probs_cross, test_labels, lam=lam_weighted)
        
        # Method 3: Proposed SI-CRC (Cross-Script Transfer)
        si_crc = ScriptInvariantCRC(loss_type="conditional_fnr", beta=0.5)
        lam_si = si_crc.calibrate(cal_probs_in, cal_labels, frags_cal, weights=weights, alpha=alpha)
        res_si = si_crc.evaluate(test_probs_cross, test_labels, frags_test, lam=lam_si)
        
        results["experiments"][alpha_str] = {
            "alpha": alpha,
            "standard_in_script": res_std_in,
            "standard_cross_script": res_std_cross,
            "weighted_non_exchangeable_crc": res_weighted,
            "proposed_si_crc": res_si,
            "fnr_gap_standard": float(res_std_cross["empirical_risk"] - res_std_in["empirical_risk"]),
            "violation_standard": bool(res_std_cross["empirical_risk"] > alpha),
            "violation_weighted": bool(res_weighted["empirical_risk"] > alpha),
            "violation_si_crc": bool(res_si["empirical_risk"] > alpha)
        }
        
        print(f"Standard In-Script FNR:    {res_std_in['empirical_risk']:.4f} (Set Size: {res_std_in['avg_set_size']:.2f})")
        print(f"Standard Cross-Script FNR: {res_std_cross['empirical_risk']:.4f} (Set Size: {res_std_cross['avg_set_size']:.2f}) -> {'VIOLATED' if res_std_cross['empirical_risk'] > alpha else 'Maintained'}")
        print(f"Weighted Non-Exch CRC FNR: {res_weighted['empirical_risk']:.4f} (Set Size: {res_weighted['avg_set_size']:.2f}) -> {'VIOLATED' if res_weighted['empirical_risk'] > alpha else 'Maintained'}")
        print(f"Proposed SI-CRC FNR:       {res_si['empirical_risk']:.4f} (Set Size: {res_si['avg_set_size']:.2f}) -> {'VIOLATED' if res_si['empirical_risk'] > alpha else 'Maintained'}")
        
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full Conformal Risk Control Comparative Evaluation")
    parser.add_argument("--prob_dir", type=str, required=True, help="Path to probabilities directory")
    parser.add_argument("--output_file", type=str, default="", help="Path to save output JSON")
    args = parser.parse_args()
    
    res = run_comparative_experiment(args.prob_dir)
    
    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nSaved full comparative results to: {args.output_file}")

