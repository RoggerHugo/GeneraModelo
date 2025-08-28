from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support
)

@dataclass
class ResultadoModelo:
    nombre: str
    metrics: Dict[str, Any]

class Comparar:
    def __init__(self):
        self.resultados: Dict[str, ResultadoModelo] = {}

    def _eval_binario(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        etiqueta_positiva: int = 1
    ) -> Dict[str, Any]:
        # Métricas base sin warnings
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, etiqueta_positiva], zero_division=0
        )

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, etiqueta_positiva])

        # Agregar probabilísticas si están disponibles
        roc_auc = None
        pr_auc = None
        best_thresh = None
        best_f1 = f1[1]  # f1 de la clase positiva con el umbral usado en y_pred

        if y_proba is not None:
            # ROC-AUC y PR-AUC (Average Precision)
            try:
                roc_auc = roc_auc_score(y_true, y_proba)
            except Exception:
                roc_auc = None
            try:
                pr_auc = average_precision_score(y_true, y_proba)
            except Exception:
                pr_auc = None

            # Búsqueda de umbral que maximiza F1 en la clase positiva
            # probamos umbrales de 0.05 a 0.95
            umbrales = np.linspace(0.05, 0.95, 19)
            f1s = []
            for t in umbrales:
                yp = (y_proba >= t).astype(int)
                _, _, f1_tmp, _ = precision_recall_fscore_support(
                    y_true, yp, labels=[0, etiqueta_positiva], zero_division=0
                )
                f1s.append(f1_tmp[1])
            idx = int(np.argmax(f1s))
            best_thresh = float(umbrales[idx])
            best_f1 = float(f1s[idx])

        # Reporte compacto
        metrics = {
            "accuracy": float(acc),
            "precision_0": float(precision[0]),
            "recall_0": float(recall[0]),
            "f1_0": float(f1[0]),
            "precision_1": float(precision[1]),
            "recall_1": float(recall[1]),
            "f1_1": float(f1[1]),
            "f1_macro": float((f1[0] + f1[1]) / 2.0),
            "confusion_matrix": cm.tolist(),
            "roc_auc": None if roc_auc is None else float(roc_auc),
            "pr_auc": None if pr_auc is None else float(pr_auc),
            "best_threshold_by_f1_pos": best_thresh,
            "best_f1_pos": best_f1
        }
        return metrics

    def evaluar_modelo(self, nombre: str, y_true, y_pred, y_proba: Optional[np.ndarray] = None):
        m = self._eval_binario(
            np.asarray(y_true),
            np.asarray(y_pred),
            None if y_proba is None else np.asarray(y_proba),
            etiqueta_positiva=1
        )
        self.resultados[nombre] = ResultadoModelo(nombre, m)
        return m

    def agregar_resultado(self, nombre: str, metrics: Dict[str, Any]):
        self.resultados[nombre] = ResultadoModelo(nombre, metrics)

    def mejor_modelo(self, criterio: str = "f1_1"):
        """
        criterio: 'f1_1' (F1 clase positiva), 'pr_auc', 'roc_auc', 'f1_macro', etc.
        """
        if not self.resultados:
            raise ValueError("No hay resultados para comparar.")
        key = None
        best = None
        for nombre, res in self.resultados.items():
            val = res.metrics.get(criterio)
            if val is None:
                # si no tiene esa métrica, ignora
                continue
            if (best is None) or (val > best):
                best = val
                key = nombre
        if key is None:
            # fallback a accuracy
            for nombre, res in self.resultados.items():
                val = res.metrics.get("accuracy", -1)
                if (best is None) or (val > best):
                    best = val
                    key = nombre
        return key, self.resultados[key].metrics