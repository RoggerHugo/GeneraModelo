# promote.py
from __future__ import annotations
import os, shutil

def run_publish(staging_dir: str, ml_service_dir: str, version: str) -> str:
    dst = os.path.join(ml_service_dir, version)  # <- NO tocar 'version' aquí
    os.makedirs(dst, exist_ok=True)
    for fname in ("modelos.pkl", "metadata.json", "signature.json"):
        shutil.copy2(os.path.join(staging_dir, fname), os.path.join(dst, fname))
    with open(os.path.join(ml_service_dir, "current.txt"), "w", encoding="utf-8") as f:
        f.write(version)
    return dst
