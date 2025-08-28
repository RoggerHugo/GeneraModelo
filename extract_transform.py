from __future__ import annotations
from typing import Tuple, Any, Dict
import pandas as pd
from Higienizar import Higienizar

def run(path_csv: str) -> Tuple[Any, Any, Any, Any, Any, Any, Any, Dict[str, Any]]:
    """
    Devuelve:
      X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler, extras
    Donde 'extras' puede incluir encoders u otros metadatos si Higienizar los expone.
    """
    h = Higienizar(path_csv)
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = h.preparar_datos()

    # Intenta recuperar encoders/orden de columnas del Higienizar (si existen)
    extras: Dict[str, Any] = {}
    if hasattr(h, "encoders"):
        extras["encoders"] = h.encoders
    if hasattr(h, "feature_names_"):
        extras["feature_names"] = list(h.feature_names_)
    elif hasattr(scaler, "feature_names_in_"):
        extras["feature_names"] = list(scaler.feature_names_in_)
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler, extras
