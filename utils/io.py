from __future__ import annotations
import os, json, hashlib
import pandas as pd
from typing import Any, Dict

def read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe el CSV: {path}")
    return pd.read_csv(path)

def write_json(obj: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def dataset_fingerprint(df: pd.DataFrame) -> str:
    # hash simple de datos y columnas
    h = hashlib.sha256()
    h.update("|".join(df.columns.astype(str)).encode())
    # sample para performance
    sample = df.head(1000).to_csv(index=False).encode()
    h.update(sample)
    return f"sha256:{h.hexdigest()}"
