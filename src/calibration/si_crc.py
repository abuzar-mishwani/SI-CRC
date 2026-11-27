"""
Script-Invariant Conformal Risk Control (SI-CRC)
Proposed Method for Reliable Cross-Script Mental Health Screening

Combines:
1. Non-Exchangeable Density-Ratio Weighting: w_i = P_test(X_i) / P_cal(X_i).
2. Tokenization-Deconfounded Nonconformity Scoring:
   Adjusts predicted confidence based on orthographic subword fragmentation discrepancy.

Formulation:
Standard score: S(x, y) = 1 - f_y(x)
SI-CRC Score:   S_SI(x, y) = (1 - f_y(x)) / phi(x)
where phi(x) = 1 + beta * max(0, (Frag(x) - Frag_cal_mean) / Frag_cal_mean)
Prediction Set: C_lambda(x) = {y : S_SI(x, y) <= lambda}
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

class ScriptInvariantCRC:
    """
    Script-Invariant Conformal Risk Control (SI-CRC).
    Restores valid False Negative Rate control across writing systems
    by deconfounding tokenization fragmentation and applying script-aware density weighting.
    """
    def __init__(
        self,
        loss_type: str = "conditional_fnr",
        pos_classes: Tuple[int, ...] = (1, 2, 3),
        beta: float = 0.5,
        clip_percentile: float = 95.0
    ):
        self.loss_type = loss_type
        self.pos_classes = set(pos_classes)
        self.beta = beta
        self.clip_percentile = clip_percentile
        self.grid = np.linspace(0.0, 1.0, 1001)
        self.frag_cal_mean: float = 1.0
        self.weights: Optional[np.ndarray] = None
        self.scaler = StandardScaler()
        self.density_model = LogisticRegression(max_iter=1000, C=1.0)
        self.ess: float = 0.0

    def compute_fragmentation(self, texts: List[str]) -> np.ndarray:
        """
        Computes subword fragmentation ratio: characters / whitespace words.
        Serves as a robust proxy for token fragmentation without requiring model reload.
        """
        frags = []
        for t in texts:
            words = str(t).strip().split()
            n_words = max(1, len(words))
            n_chars = len(str(t).strip())
            frags.append(n_chars / n_words)
        return np.array(frags, dtype=np.float64)

    def compute_deconfounding_factor(self, frags: np.ndarray) -> np.ndarray:
        """
        phi(x) = 1 + beta * max(0, (Frag(x) - Frag_cal_mean) / Frag_cal_mean)
        Compensates for increased subword fragmentation in the transferred script.
        """
        relative_frag = (frags - self.frag_cal_mean) / max(1e-5, self.frag_cal_mean)
        phi = 1.0 + self.beta * np.maximum(0.0, relative_frag)
        return phi

    def fit_weights(self, cal_features: np.ndarray, test_features: np.ndarray) -> np.ndarray:
        """
        Density-ratio weighting based on orthographic features.
        """
        n_cal = len(cal_features)
        n_test = len(test_features)
        X = np.vstack([cal_features, test_features])
        y = np.concatenate([np.zeros(n_cal), np.ones(n_test)])
        
        X_scaled = self.scaler.fit_transform(X)
        self.density_model.fit(X_scaled, y)
        
        cal_scaled = self.scaler.transform(cal_features)
        p_test = np.clip(self.density_model.predict_proba(cal_scaled)[:, 1], 1e-4, 1.0 - 1e-4)
        odds = (p_test / (1.0 - p_test)) * (n_cal / n_test)
        
        clip_val = np.percentile(odds, self.clip_percentile)
        weights = np.clip(odds, 1e-3, clip_val)
        
        # Self-normalization: E_{P_cal}[w(X)] = 1.0
        weights = weights / np.mean(weights)
        
        sum_w = np.sum(weights)
        self.ess = float((sum_w ** 2) / np.sum(weights ** 2))
        self.weights = weights
        return weights

    def predict_sets(
        self,
        probs: np.ndarray,
        frags: np.ndarray,
        lam: float
    ) -> List[List[int]]:
        """
        Generate prediction sets:
        S_SI(x, y) = (1 - prob_y) / phi(x) <= lambda
        <=> 1 - prob_y <= lambda * phi(x)
        <=> prob_y >= 1 - (lambda * phi(x))
        """
        phi = self.compute_deconfounding_factor(frags)
        sets = []
        for p, phi_i in zip(probs, phi):
            effective_threshold = max(0.0, 1.0 - (lam * phi_i))
            s = np.where(p >= effective_threshold)[0].tolist()
            sets.append(s)
        return sets

    def compute_loss(self, sets: List[List[int]], labels: np.ndarray) -> np.ndarray:
        """Compute sample-wise loss in [0, 1]."""
        losses = np.zeros(len(labels), dtype=np.float64)
        for i, (s, y) in enumerate(zip(sets, labels)):
            is_pos = (y in self.pos_classes)
            in_set = (y in s)
            if self.loss_type == "conditional_fnr":
                losses[i] = 0.0 if in_set else 1.0 if is_pos else np.nan
            elif self.loss_type == "joint_fnr":
                losses[i] = 1.0 if (is_pos and not in_set) else 0.0
            elif self.loss_type == "miscoverage":
                losses[i] = 0.0 if in_set else 1.0
        return losses

    def calibrate(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_frags: np.ndarray,
        weights: Optional[np.ndarray] = None,
        alpha: float = 0.05
    ) -> float:
        """
        SI-CRC Calibration combining deconfounding and weighted risk control.
        """
        self.frag_cal_mean = float(np.mean(cal_frags))
        
        if self.loss_type == "conditional_fnr":
            valid_mask = np.isin(cal_labels, list(self.pos_classes))
            sub_probs = cal_probs[valid_mask]
            sub_labels = cal_labels[valid_mask]
            sub_frags = cal_frags[valid_mask]
            sub_w = weights[valid_mask] if weights is not None else np.ones(np.sum(valid_mask))
        else:
            sub_probs = cal_probs
            sub_labels = cal_labels
            sub_frags = cal_frags
            sub_w = weights if weights is not None else np.ones(len(cal_labels))

        sum_w = np.sum(sub_w)
        w_tilde = sub_w / (sum_w + 1.0)
        finite_correction = 1.0 / (sum_w + 1.0)

        # Vectorized SI-CRC score: (1 - prob(true_class)) / phi(x)
        phi_cal = self.compute_deconfounding_factor(sub_frags)
        true_class_probs = sub_probs[np.arange(len(sub_labels)), sub_labels]
        sub_scores = (1.0 - true_class_probs) / phi_cal

        best_lam = 1.0
        for lam in self.grid:
            losses = (sub_scores > lam).astype(np.float64)
            weighted_risk = np.sum(w_tilde * losses) + finite_correction
            if weighted_risk <= alpha:
                best_lam = lam
                break

        return float(best_lam)

    def evaluate(
        self,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        test_frags: np.ndarray,
        lam: float
    ) -> Dict[str, float]:
        """
        Evaluate empirical risk, set size, and coverage on target script test data.
        """
        sets = self.predict_sets(test_probs, test_frags, lam)
        losses = self.compute_loss(sets, test_labels)
        
        if self.loss_type == "conditional_fnr":
            empirical_risk = float(np.nanmean(losses))
        else:
            empirical_risk = float(np.mean(losses))
            
        set_sizes = [len(s) for s in sets]
        avg_set_size = float(np.mean(set_sizes))
        coverage = float(np.mean([y in s for s, y in zip(sets, test_labels)]))
        pos_coverage = float(np.mean([y in s for s, y in zip(sets, test_labels) if y in self.pos_classes]))
        
        return {
            "lambda_hat": float(lam),
            "empirical_risk": empirical_risk,
            "avg_set_size": avg_set_size,
            "overall_coverage": coverage,
            "positive_class_coverage": pos_coverage,
            "effective_sample_size": float(self.ess)
        }

