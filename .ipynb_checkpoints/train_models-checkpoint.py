from __future__ import annotations
from typing import Dict, Any, Tuple
import inspect

from RandomForestModel import RandomForestModel
from XGBoostModel import XGBoostModel
from SVMModel import SVMModel


def _split_params_for_wrapper_and_estimator(cls, cfg: Dict[str, Any], wrapper_only: set[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Separa 'cfg' en: 
      - kwargs para el __init__ del wrapper (según su firma)
      - kwargs sobrantes para setearse en el estimador interno (.model.set_params)
    Además, 'wrapper_only' define claves reservadas del wrapper (p.ej. 'problem_type', 'num_class').
    """
    if cfg is None:
        return {}, {}
    sig = inspect.signature(cls.__init__)
    allowed = {p.name for p in sig.parameters.values() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    allowed.discard("self")

    # kwargs que el wrapper acepta
    wrap_kwargs = {k: v for k, v in cfg.items() if (k in allowed and v is not None)}

    # el resto (no aceptados por el wrapper) -> intentaremos aplicarlos al estimador interno
    est_kwargs = {k: v for k, v in cfg.items() if (k not in wrap_kwargs and k not in wrapper_only and v is not None)}
    return wrap_kwargs, est_kwargs


def _unwrap_estimator(obj):
    """Devuelve el estimador real del wrapper."""
    if hasattr(obj, "get_model") and callable(obj.get_model):
        return obj.get_model()
    for attr in ("model", "modelo", "clf", "estimator"):
        if hasattr(obj, attr):
            return getattr(obj, attr)
    return obj


def train_all(X_train, y_train, X_train_scaled, config: Dict[str, Any]) -> Dict[str, Any]:
    modelos: Dict[str, Any] = {}

    # ------------------ RandomForest ------------------
    rf_cfg = config.get("RandomForest", {}) or {}
    # Tu wrapper solo acepta: problem_type, n_estimators
    rf_wrap, rf_est = _split_params_for_wrapper_and_estimator(
        RandomForestModel, rf_cfg, wrapper_only={"problem_type", "n_estimators"}
    )
    rf = RandomForestModel(**rf_wrap)
    # aplica hiperparámetros adicionales al estimador scikit-learn
    if hasattr(rf, "model") and rf.model is not None and rf_est:
        try:
            rf.model.set_params(**rf_est)
        except Exception:
            pass
    rf.entrenar(X_train, y_train)
    modelos["RandomForest"] = _unwrap_estimator(rf)

    # ------------------ XGBoost ------------------
    xgb_cfg = config.get("XGBoost", {}) or {}
    # Tu wrapper acepta: problem_type, num_class
    xgb_wrap, xgb_est = _split_params_for_wrapper_and_estimator(
        XGBoostModel, xgb_cfg, wrapper_only={"problem_type", "num_class"}
    )
    xgb = XGBoostModel(**xgb_wrap)
    if hasattr(xgb, "model") and xgb.model is not None and xgb_est:
        try:
            xgb.model.set_params(**xgb_est)
        except Exception:
            pass
    xgb.entrenar(X_train, y_train)
    modelos["XGBoost"] = _unwrap_estimator(xgb)

    # ------------------ SVM (usa datos escalados) ------------------
    svm_cfg = config.get("SVM", {}) or {}
    # Tu wrapper acepta: problem_type, kernel, C, gamma, probability, class_weight, random_state
    svm_wrap, svm_est = _split_params_for_wrapper_and_estimator(
        SVMModel, svm_cfg, wrapper_only={"problem_type", "kernel", "C", "gamma", "probability", "class_weight", "random_state"}
    )
    svm = SVMModel(**svm_wrap)
    if hasattr(svm, "model") and svm.model is not None and svm_est:
        try:
            svm.model.set_params(**svm_est)
        except Exception:
            pass
    svm.entrenar(X_train_scaled, y_train)
    modelos["SVM"] = _unwrap_estimator(svm)

    return modelos
