"""
Evaluation Metrics for Causal Inference and Spatiotemporal Prediction.
Computes RMSE, MAE, R2, Average Treatment Effect (ATE), and Individual Treatment Effects (ITE).
"""

import numpy as np
from typing import Dict

def evaluate_causal_metrics(y_true: np.ndarray, y_pred_factual: np.ndarray, 
                            y_pred_cf: np.ndarray) -> Dict[str, float]:
    """
    Computes statistical and causal treatment effect evaluation metrics.
    
    Args:
        y_true: True factual PM2.5 values [N]
        y_pred_factual: Predicted factual PM2.5 values [N]
        y_pred_cf: Predicted counterfactual PM2.5 values [N]
        
    Returns:
        dictionary of calculated metrics
    """
    y_true = np.array(y_true).flatten()
    y_pred_factual = np.array(y_pred_factual).flatten()
    y_pred_cf = np.array(y_pred_cf).flatten()
    
    # Factual prediction metrics
    mae = np.mean(np.abs(y_true - y_pred_factual))
    rmse = np.sqrt(np.mean((y_true - y_pred_factual) ** 2))
    
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred_factual) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    # Causal / Counterfactual treatment metrics
    # Individual Treatment Effect (ITE) = Y(do(X=x*)) - Y(factual)
    ite = y_pred_cf - y_pred_factual
    ate = np.mean(ite)
    max_ite_reduction = np.min(ite)  # Most negative reduction
    mean_pct_reduction = np.mean(ite / (y_pred_factual + 1e-5)) * 100.0
    
    return {
        "factual_mae": float(mae),
        "factual_rmse": float(rmse),
        "factual_r2": float(r2),
        "ate": float(ate),
        "max_ite_reduction": float(max_ite_reduction),
        "mean_pct_reduction": float(mean_pct_reduction)
    }