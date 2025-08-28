from __future__ import annotations
import argparse, os, yaml, pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

from utils.io import dataset_fingerprint
from extract_transform import run as etl_run
from train_models import train_all
from evaluate_models import evaluate_all, select_best
from package_bundle import package_bundle
from promote import run_publish

TZ = ZoneInfo("America/Mexico_City")

def build_version(source: str | None) -> str:
    """Si source es 'auto' o vacío → timestamp local MX; si no, devuelve tal cual."""
    if not source or str(source).strip().lower() == "auto":
        return datetime.now(TZ).strftime("%Y%m%d-%H%M%S")
    return str(source).strip()

def main(cfg_path: str, cli_version: str | None = None):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolver rutas relativas al YAML
    cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
    csv_path = cfg["data"]["source_csv"]
    if not os.path.isabs(csv_path):
        csv_path = os.path.normpath(os.path.join(cfg_dir, csv_path))

    # ---- RESOLUCIÓN DE VERSIÓN (cfg -> env -> cli) ----
    cfg_ver = str((cfg.get("publish") or {}).get("version", "auto")).strip()
    env_ver = os.getenv("PUBLISH_VERSION")  # opcional
    version = build_version(cli_version or env_ver or cfg_ver)
    print(f">> Versión (cfg='{cfg_ver}', env='{env_ver}', cli='{cli_version}') -> FINAL: {version}")

    # Carpetas
    staging_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "staging", version)
    os.makedirs(staging_dir, exist_ok=True)

    ml_service_dir = cfg["publish"]["out_dir"]
    if not os.path.isabs(ml_service_dir):
        ml_service_dir = os.path.normpath(os.path.join(cfg_dir, ml_service_dir))

    # 1) ETL
    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc, scaler, extras) = etl_run(csv_path)
    feature_names = extras.get("feature_names")
    encoders = extras.get("encoders", {})

    # 2) Entrenar
    modelos = train_all(X_train, y_train, X_train_sc, cfg["models"])

    # 3) Evaluar
    metrics = evaluate_all(modelos, X_test, y_test, X_test_sc)
    best = select_best(metrics, cfg["selection"]["metric"])
    print(">> Mejor modelo por", cfg["selection"]["metric"], ":", best)

    # 4) Fingerprint
    X_all = pd.concat([X_train, X_test], axis=0)
    data_fp = dataset_fingerprint(X_all)

    # 5) Features si faltan
    if feature_names is None:
        if hasattr(scaler, "feature_names_in_"):
            feature_names = list(scaler.feature_names_in_)
        else:
            feature_names = list(X_train.columns)

    # 6) Empaquetar (staging/<version>/...)
    package_bundle(
        modelos=modelos,
        scaler=scaler,
        encoders=encoders,
        feature_names=feature_names,
        metrics=metrics,
        version=version,              # <<— timestamp en metadata.json
        data_fingerprint=data_fp,
        out_dir=staging_dir
    )

    # 7) Promover a ml-service/<version>/...
    dst = run_publish(
        staging_dir=staging_dir,
        ml_service_dir=ml_service_dir,
        version=version              # <<— carpeta con timestamp
    )
    print(">> Publicado en:", dst)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default="configs/train.yaml")
    parser.add_argument("--version", "-v", help="Override de versión; usa 'auto' para timestamp")
    args = parser.parse_args()
    main(args.config, cli_version=args.version)
