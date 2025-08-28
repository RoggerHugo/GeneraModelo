from __future__ import annotations
import os, pickle
from typing import Dict, Any, List
from utils.io import write_json

def build_signature(feature_names: List[str]) -> Dict[str, Any]:
    # Puedes enriquecer con defaults si quieres
    return {
        "features_order": feature_names,
        "defaults": {},
        "threshold": 0.5
    }

def package_bundle(
    modelos: Dict[str, Any],
    scaler,
    encoders: Dict[str, Any],
    feature_names: List[str],
    metrics: Dict[str, Dict[str, float]],
    version: str,
    data_fingerprint: str,
    out_dir: str
):
    os.makedirs(out_dir, exist_ok=True)
    # 1) modelos.pkl (formato que ya usas)
    bundle = {
        "modelos": modelos,
        "scaler": scaler,
        "encoders": encoders or {}
    }
    with open(os.path.join(out_dir, "modelos.pkl"), "wb") as f:
        pickle.dump(bundle, f)

    # 2) metadata.json
    metadata = {
        "version": version,
        "framework": {"sklearn": "1.4.2"},  # ajusta si cambias versión
        "metrics": metrics,
        "features": feature_names,
        "training_data_fingerprint": data_fingerprint
    }
    write_json(metadata, os.path.join(out_dir, "metadata.json"))

    # 3) signature.json
    signature = build_signature(feature_names)
    write_json(signature, os.path.join(out_dir, "signature.json"))
