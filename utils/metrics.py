from __future__ import annotations
import numpy as np
from typing import Dict
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    average_precision_score, brier_score_loss
)

def compute_all(y_true, y_pred, y_proba=None) -> Dict[str, float]:
    m: Dict[str, float] = {}
    classes = np.unique(y_true)
    multi = len(classes) > 2

    avg = "binary"
    if multi:
        avg = "weighted"  # o "macro"

    m["f1"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
    m["precision"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
    m["recall"] = recall_score(y_true, y_pred, average=avg, zero_division=0)

    if not multi and y_proba is not None:
        m["auc"] = roc_auc_score(y_true, y_proba)
        m["pr_auc"] = average_precision_score(y_true, y_proba)
        m["brier"] = brier_score_loss(y_true, y_proba)
    else:
        m["auc"] = np.nan
        m["pr_auc"] = np.nan
        m["brier"] = np.nan
    return m
