"""
Standard Conformal Risk Control (CRC) Implementation
Reference: Angelopoulos et al. (2024), "Conformal Risk Control", ICLR 2024.

Provides finite-sample risk guarantees under exchangeability for monotone loss functions.
Specifically implements:
1. Conditional False Negative Rate (FNR) Risk Control (conditioned on positive severity classes).
2. Joint False Negative Rate Risk Control.
3. Overall Miscoverage (1 - Coverage).
4. Prediction Set Cardinality (Specificity evaluation).
5. Cross-Script Transfer Evaluation and Violation Rate computation over repeated splits.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional

class StandardCRC:
    """
    Standard Conformal Risk Control for multi-class classification.
    Constructs prediction sets: C_lambda(x) = {y : f_y(x) >= 1 - lambda}
    where lambda in [0, 1]. As lambda increases, C_lambda(x) grows monotonically.
    """
    def __init__(self, loss_type: str = "conditional_fnr", pos_classes: Tuple[int, ...] = (1, 2, 3)):
        """
        loss_type:
            - 'conditional_fnr': E[I(Y not in C(X)) | Y in pos_classes]
            - 'joint_fnr': E[I(Y in pos_classes and Y not in C(X))]
            - 'miscoverage': E[I(Y not in C(X))]
        pos_classes: Tuple of class indices considered positive for clinical risk screening.
                     In 4-class mental health: 0=non-depression, 1=mild, 2=moderate, 3=severe.
                     So pos_classes=(1, 2, 3).
        """
        self.loss_type = loss_type
        self.pos_classes = set(pos_classes)
        self.lambda_hat: Optional[float] = None
        self.grid = np.linspace(0.0, 1.0, 1001)

    def predict_sets(self, probs: np.ndarray, lam: float) -> List[List[int]]:
        """
        Generate prediction sets for a given threshold lambda:
        C_lambda(x) = {y : prob_y >= 1 - lambda}
        """
        threshold = 1.0 - lam
        # If threshold <= 0, all classes are included
        # If threshold > 1, empty set
        sets = []
        for p in probs:
            s = np.where(p >= threshold)[0].tolist()
            # If set is empty and threshold == 1.0 (lambda == 0), keep empty
            sets.append(s)
        return sets

    def compute_loss(self, sets: List[List[int]], labels: np.ndarray) -> np.ndarray:
        """
        Compute sample-wise loss L(C_lambda(X_i), Y_i) in [0, 1].
        """
        losses = np.zeros(len(labels), dtype=np.float64)
        for i, (s, y) in enumerate(zip(sets, labels)):
            is_pos = (y in self.pos_classes)
            in_set = (y in s)
            
            if self.loss_type == "conditional_fnr":
                if is_pos:
                    losses[i] = 0.0 if in_set else 1.0
                else:
                    losses[i] = np.nan  # Conditioned out
            elif self.loss_type == "joint_fnr":
                if is_pos and not in_set:
                    losses[i] = 1.0
                else:
                    losses[i] = 0.0
            elif self.loss_type == "miscoverage":
                losses[i] = 0.0 if in_set else 1.0
            else:
                raise ValueError(f"Unknown loss_type: {self.loss_type}")
                
        return losses

    def calibrate(self, cal_probs: np.ndarray, cal_labels: np.ndarray, alpha: float = 0.05) -> float:
        """
        Select lambda_hat on calibration data using Angelopoulos et al. (2024) Theorem 1:
        lambda_hat = inf { lambda : (n / (n + 1)) * R_hat(lambda) + (B / (n + 1)) <= alpha }
        where B = 1.0 is the upper bound of the loss function.
        Vectorized for millisecond computation.
        """
        n_total = len(cal_labels)
        true_class_probs = cal_probs[np.arange(n_total), cal_labels]
        scores = 1.0 - true_class_probs
        
        if self.loss_type == "conditional_fnr":
            valid_mask = np.isin(cal_labels, list(self.pos_classes))
            sub_scores = scores[valid_mask]
            n = len(sub_scores)
        else:
            sub_scores = scores
            n = n_total
            
        if n == 0:
            raise ValueError("No calibration samples available for the specified loss condition!")
            
        finite_correction = 1.0 / (n + 1)
        scale = n / (n + 1)
        
        # Vectorized evaluation over the grid
        # For each lam in grid, sample is miscovered if scores > lam
        best_lam = 1.0
        for lam in self.grid:
            r_hat = np.mean(sub_scores > lam)
            corrected_risk = (scale * r_hat) + finite_correction
            if corrected_risk <= alpha:
                best_lam = lam
                break
                
        self.lambda_hat = float(best_lam)
        return self.lambda_hat

    def evaluate(self, test_probs: np.ndarray, test_labels: np.ndarray, lam: Optional[float] = None) -> Dict[str, float]:
        """
        Evaluate empirical risk, coverage, and prediction set size on test data.
        """
        if lam is None:
            if self.lambda_hat is None:
                raise ValueError("Model must be calibrated before evaluation, or provide lam explicitly.")
            lam = self.lambda_hat
            
        sets = self.predict_sets(test_probs, lam)
        losses = self.compute_loss(sets, test_labels)
        
        if self.loss_type == "conditional_fnr":
            empirical_risk = float(np.nanmean(losses))
        else:
            empirical_risk = float(np.mean(losses))
            
        # Prediction set sizes
        set_sizes = [len(s) for s in sets]
        avg_set_size = float(np.mean(set_sizes))
        median_set_size = float(np.median(set_sizes))
        
        # Overall coverage
        coverage = float(np.mean([y in s for s, y in zip(sets, test_labels)]))
        
        # Positive class coverage specifically
        pos_mask = np.isin(test_labels, list(self.pos_classes))
        pos_coverage = float(np.mean([y in s for s, y in zip(sets, test_labels) if y in self.pos_classes])) if np.sum(pos_mask) > 0 else 0.0
        
        return {
            "lambda_hat": float(lam),
            "empirical_risk": empirical_risk,
            "avg_set_size": avg_set_size,
            "median_set_size": median_set_size,
            "overall_coverage": coverage,
            "positive_class_coverage": pos_coverage
        }

def run_cross_script_crc_experiment(
    prob_dir: str,
    alpha: float = 0.05,
    n_trials: int = 100,
    seed: int = 42
) -> Dict:
    """
    Evaluates:
    1. In-script CRC (calibrated on Source Script, tested on Source Script).
    2. Cross-script CRC (calibrated on Source Script, tested on Target Script).
    3. 100-trial bootstrap splitting to calculate empirical violation rate:
       P(Empirical Risk > alpha).
    """
    np.random.seed(seed)
    
    cal_probs_in = np.load(os.path.join(prob_dir, "cal_probs_in_script.npy"))
    cal_probs_cross = np.load(os.path.join(prob_dir, "cal_probs_cross_script.npy"))
    test_probs_in = np.load(os.path.join(prob_dir, "test_probs_in_script.npy"))
    test_probs_cross = np.load(os.path.join(prob_dir, "test_probs_cross_script.npy"))
    cal_labels = np.load(os.path.join(prob_dir, "cal_labels.npy"))
    test_labels = np.load(os.path.join(prob_dir, "test_labels.npy"))
    
    # 1. Deterministic Evaluation on standard splits
    crc_in = StandardCRC(loss_type="conditional_fnr")
    lam_in = crc_in.calibrate(cal_probs_in, cal_labels, alpha=alpha)
    res_in_script = crc_in.evaluate(test_probs_in, test_labels)
    
    # Evaluate the EXACT SAME lambda_hat on cross-script test data
    res_cross_transfer = crc_in.evaluate(test_probs_cross, test_labels)
    
    # 2. Repeated Resampling (100 trials) to assess Violation Rate
    # Pool calibration and test sets (total = 1598 + 1599 = 3197 pairs) to test exchangeability rigorously
    pooled_probs_in = np.vstack([cal_probs_in, test_probs_in])
    pooled_probs_cross = np.vstack([cal_probs_cross, test_probs_cross])
    pooled_labels = np.concatenate([cal_labels, test_labels])
    n_total = len(pooled_labels)
    n_cal = len(cal_labels)
    
    in_violations = 0
    cross_violations = 0
    in_risks = []
    cross_risks = []
    in_sizes = []
    cross_sizes = []
    
    for trial in range(n_trials):
        # Permute indices
        perm = np.random.permutation(n_total)
        cal_idx = perm[:n_cal]
        test_idx = perm[n_cal:]
        
        # Calibrate on in-script
        trial_crc = StandardCRC(loss_type="conditional_fnr")
        lam = trial_crc.calibrate(pooled_probs_in[cal_idx], pooled_labels[cal_idx], alpha=alpha)
        
        # Test on in-script
        eval_in = trial_crc.evaluate(pooled_probs_in[test_idx], pooled_labels[test_idx], lam=lam)
        in_risks.append(eval_in["empirical_risk"])
        in_sizes.append(eval_in["avg_set_size"])
        if eval_in["empirical_risk"] > alpha:
            in_violations += 1
            
        # Test on cross-script
        eval_cross = trial_crc.evaluate(pooled_probs_cross[test_idx], pooled_labels[test_idx], lam=lam)
        cross_risks.append(eval_cross["empirical_risk"])
        cross_sizes.append(eval_cross["avg_set_size"])
        if eval_cross["empirical_risk"] > alpha:
            cross_violations += 1
            
    summary = {
        "alpha_target": alpha,
        "n_trials": n_trials,
        "standard_split": {
            "in_script": res_in_script,
            "cross_script": res_cross_transfer,
            "fnr_gap": float(res_cross_transfer["empirical_risk"] - res_in_script["empirical_risk"]),
            "violation_on_standard_cross": bool(res_cross_transfer["empirical_risk"] > alpha)
        },
        "resampling_analysis": {
            "in_script_violation_rate": float(in_violations / n_trials),
            "cross_script_violation_rate": float(cross_violations / n_trials),
            "in_script_mean_risk": float(np.mean(in_risks)),
            "in_script_std_risk": float(np.std(in_risks)),
            "cross_script_mean_risk": float(np.mean(cross_risks)),
            "cross_script_std_risk": float(np.std(cross_risks)),
            "in_script_mean_set_size": float(np.mean(in_sizes)),
            "cross_script_mean_set_size": float(np.mean(cross_sizes))
        }
    }
    
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Standard Conformal Risk Control")
    parser.add_argument("--prob_dir", type=str, required=True, help="Directory containing saved probability arrays")
    parser.add_argument("--alpha", type=float, default=0.05, help="Target risk budget (e.g., 0.05 for 5% FNR)")
    parser.add_argument("--trials", type=int, default=100, help="Number of bootstrap/resampling trials")
    parser.add_argument("--output_file", type=str, default="", help="Path to save JSON results")
    args = parser.parse_args()
    
    print(f"Running Standard CRC Experiment on: {args.prob_dir}")
    print(f"Target FNR (alpha): {args.alpha} | Trials: {args.trials}")
    
    results = run_cross_script_crc_experiment(args.prob_dir, alpha=args.alpha, n_trials=args.trials)
    
    print("\n" + "="*60)
    print("STANDARD CONFORMAL RISK CONTROL (CRC) EVALUATION REPORT")
    print("="*60)
    print(f"Target Alpha (Risk Budget): {args.alpha:.2%}")
    print("\n--- Standard Split Results ---")
    print(f"In-Script Calibrated Lambda: {results['standard_split']['in_script']['lambda_hat']:.4f}")
    print(f"In-Script Test FNR:          {results['standard_split']['in_script']['empirical_risk']:.4f} (Avg Set Size: {results['standard_split']['in_script']['avg_set_size']:.2f})")
    print(f"Cross-Script Test FNR:       {results['standard_split']['cross_script']['empirical_risk']:.4f} (Avg Set Size: {results['standard_split']['cross_script']['avg_set_size']:.2f})")
    print(f"Cross-Script FNR Gap:        {results['standard_split']['fnr_gap']:+.4f}")
    print(f"Standard Split Violation:    {'YES (GUARANTEE BROKEN!)' if results['standard_split']['violation_on_standard_cross'] else 'NO (Maintained)'}")
    
    print("\n--- 100-Trial Resampling Distribution ---")
    print(f"In-Script Mean Risk:         {results['resampling_analysis']['in_script_mean_risk']:.4f} +/- {results['resampling_analysis']['in_script_std_risk']:.4f}")
    print(f"Cross-Script Mean Risk:      {results['resampling_analysis']['cross_script_mean_risk']:.4f} +/- {results['resampling_analysis']['cross_script_std_risk']:.4f}")
    print(f"In-Script Violation Rate:    {results['resampling_analysis']['in_script_violation_rate']:.2%}")
    print(f"Cross-Script Violation Rate: {results['resampling_analysis']['cross_script_violation_rate']:.2%}")
    print("="*60)
    
    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved CRC report to: {args.output_file}")

