from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
from utils.metrics import compute_all

# data-pipeline/evaluate_models.py (fragmento)
def _prob(est, X, y_true):
    # solo tiene sentido devolver proba en binario
    import numpy as np
    if len(np.unique(y_true)) > 2:
        return None
    if hasattr(est, "predict_proba"):
        p = est.predict_proba(X)
        return p[:, 1]
    if hasattr(est, "decision_function"):
        d = est.decision_function(X).ravel()
        return 1.0 / (1.0 + np.exp(-d))
    return None

def evaluate_all(modelos, X_test, y_test, X_test_scaled):
    results = {}
    for name, est in modelos.items():
        X = X_test_scaled if name.upper().startswith("SVM") else X_test
        y_pred = est.predict(X)
        y_proba = _prob(est, X, y_test)
        results[name] = compute_all(y_test, y_pred, y_proba)
    return results

def select_best(results: Dict[str, Dict[str, float]], metric: str = "auc") -> str:
    metric = metric.lower()
    key = metric if metric in ("auc","f1","pr_auc") else "auc"
    # para Brier invertimos (menor es mejor)
    if metric == "brier_inv":
        return max(results, key=lambda m: -results[m].get("brier", np.inf))
    return max(results, key=lambda m: results[m].get(key, float("-inf")))
