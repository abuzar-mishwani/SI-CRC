"""
Weighted Non-Exchangeable Conformal Risk Control (Weighted CRC)
References:
1. Farinhas, Zerva, Ulmer, Martins (ICLR 2024), "Non-Exchangeable Conformal Risk Control".
2. Tibshirani, Barber, Candes, Ramdas (NeurIPS 2019), "Conformal Prediction Under Covariate Shift".
3. Barber, Candes, Ramdas, Tibshirani (Annals of Statistics 2023), "Conformal Prediction Beyond Exchangeability".

Implements density-ratio weighting based on orthographic and tokenization features:
w(x) = P_test(x) / P_cal(x)
Uses bounded weight clipping and computes Effective Sample Size (ESS).
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.tokenization.orthographic_features import extract_feature_matrix

class WeightedNonExchangeableCRC:
    """
    Weighted Conformal Risk Control for script-shifted distributions.
    Weights calibration examples by their orthographic similarity / density ratio
    relative to the target script distribution.
    """
    def __init__(
        self,
        loss_type: str = "conditional_fnr",
        pos_classes: Tuple[int, ...] = (1, 2, 3),
        clip_percentile: float = 95.0
    ):
        self.loss_type = loss_type
        self.pos_classes = set(pos_classes)
        self.clip_percentile = clip_percentile
        self.grid = np.linspace(0.0, 1.0, 1001)
        self.weights: Optional[np.ndarray] = None
        self.scaler = StandardScaler()
        self.density_model = LogisticRegression(max_iter=1000, C=1.0)
        self.ess: float = 0.0

    def fit_density_ratio(
        self,
        cal_features: np.ndarray,
        test_features: np.ndarray
    ) -> np.ndarray:
        """
        Estimate density ratio w_i = P_test(z_i) / P_cal(z_i) using probabilistic classification.
        Labels: 0 = Calibration (Source Script), 1 = Test (Target Script).
        """
        n_cal = len(cal_features)
        n_test = len(test_features)
        
        X = np.vstack([cal_features, test_features])
        y = np.concatenate([np.zeros(n_cal), np.ones(n_test)])
        
        X_scaled = self.scaler.fit_transform(X)
        self.density_model.fit(X_scaled, y)
        
        # Predict P(D=1 | z) on calibration set
        cal_scaled = self.scaler.transform(cal_features)
        probs_test_class = self.density_model.predict_proba(cal_scaled)[:, 1]
        
        # Avoid division by zero: clip probabilities in [1e-4, 1 - 1e-4]
        probs_test_class = np.clip(probs_test_class, 1e-4, 1.0 - 1e-4)
        
        # Odds ratio = P(D=1|z) / P(D=0|z) * (N_cal / N_test)
        odds = (probs_test_class / (1.0 - probs_test_class)) * (n_cal / n_test)
        
        # Weight clipping to prevent unbounded variance
        clip_val = np.percentile(odds, self.clip_percentile)
        weights = np.clip(odds, a_min=1e-3, a_max=clip_val)
        
        # Self-normalization: E_{P_cal}[w(X)] = 1.0 (Sugiyama et al., Tibshirani et al. 2019)
        weights = weights / np.mean(weights)
        
        # Effective Sample Size (ESS) = (sum w)^2 / sum(w^2)
        sum_w = np.sum(weights)
        sum_w_sq = np.sum(weights ** 2)
        self.ess = float((sum_w ** 2) / sum_w_sq)
        
        self.weights = weights
        return weights

    def predict_sets(self, probs: np.ndarray, lam: float) -> List[List[int]]:
        """Prediction set C_lambda(x) = {y : prob_y >= 1 - lambda}"""
        threshold = 1.0 - lam
        sets = []
        for p in probs:
            s = np.where(p >= threshold)[0].tolist()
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
        weights: np.ndarray,
        alpha: float = 0.05
    ) -> float:
        """
        Non-exchangeable weighted CRC calibration (Farinhas et al., 2024):
        lambda_hat = inf { lambda : sum_{i=1}^n w_tilde_i * L_i + w_tilde_{n+1} * B <= alpha }
        where w_tilde_i = w_i / (sum_{j=1}^n w_j + 1)
        """
        if self.loss_type == "conditional_fnr":
            valid_mask = np.isin(cal_labels, list(self.pos_classes))
            sub_probs = cal_probs[valid_mask]
            sub_labels = cal_labels[valid_mask]
            sub_weights = weights[valid_mask]
        else:
            sub_probs = cal_probs
            sub_labels = cal_labels
            sub_weights = weights

        sum_w = np.sum(sub_weights)
        w_tilde = sub_weights / (sum_w + 1.0)
        finite_correction = 1.0 / (sum_w + 1.0)

        # Vectorized nonconformity score: 1 - prob(true_class)
        true_class_probs = sub_probs[np.arange(len(sub_labels)), sub_labels]
        sub_scores = 1.0 - true_class_probs

        best_lam = 1.0
        for lam in self.grid:
            losses = (sub_scores > lam).astype(np.float64)
            weighted_risk = np.sum(w_tilde * losses) + finite_correction
            if weighted_risk <= alpha:
                best_lam = lam
                break

        return float(best_lam)

    def evaluate(self, test_probs: np.ndarray, test_labels: np.ndarray, lam: float) -> Dict[str, float]:
        """Evaluate empirical risk and set size on test data."""
        sets = self.predict_sets(test_probs, lam)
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

