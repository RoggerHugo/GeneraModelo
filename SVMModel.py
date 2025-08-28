from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

class SVMModel:
    def __init__(
        self,
        problem_type="binary",
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,           # NEW: para obtener predict_proba
        class_weight=None,          # NEW: usa "balanced" si tienes desbalance
        random_state=42             # NEW: mantener reproducibilidad
    ):
        """
        Inicializa el modelo SVM según el tipo de problema.
        problem_type: "binary", "multiclass", "regression"
        kernel, C, gamma: parámetros comunes para SVC/SVR
        probability: habilita predict_proba en clasificación
        class_weight: usar "balanced" para clases desbalanceadas
        """
        self.problem_type = problem_type
        self.model = None

        if problem_type in ("binary", "multiclass"):
            self.model = SVC(
                kernel=kernel,
                C=C,
                gamma=gamma,
                probability=probability,   # NEW
                class_weight=class_weight, # NEW
                random_state=random_state  # NEW
            )
        elif problem_type == "regression":
            self.model = SVR(kernel=kernel, C=C, gamma=gamma)
        else:
            raise ValueError("problem_type debe ser 'binary', 'multiclass' o 'regression'.")

    def entrenar(self, X_train, y_train):
        if self.model is None:
            raise RuntimeError("El modelo SVM no se inicializó correctamente.")
        print(f"Entrenando modelo SVM para {self.problem_type}...")
        self.model.fit(X_train, y_train)
        print("Entrenamiento de SVM completado.")

    def evaluar(self, X_test, y_test):
        if self.model is None:
            raise RuntimeError("El modelo SVM no está entrenado o inicializado.")

        print(f"Evaluando modelo SVM para {self.problem_type}...")
        if self.problem_type in ["binary", "multiclass"]:
            y_pred = self.model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            # NEW: intentar probabilidades (sirve para ROC/PR AUC y ajustar umbral)
            y_proba = None
            try:
                proba = self.model.predict_proba(X_test)
                if proba is not None and proba.shape[1] > 1:
                    y_proba = proba[:, 1]  # prob de la clase positiva
            except Exception:
                y_proba = None

            # NEW: evitar UndefinedMetricWarning con zero_division=0
            report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            print(f"Precisión (Accuracy) de SVM: {acc:.4f}")
            print("Reporte de Clasificación:")
            print(classification_report(y_test, y_pred, zero_division=0))

            # NEW: devolver también y_pred y y_proba para Comparar
            return {"accuracy": acc, "report": report_dict, "y_pred": y_pred, "y_proba": y_proba}

        elif self.problem_type == "regression":
            y_pred = self.model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            print(f"Error Cuadrático Medio (MSE) de SVM: {mse:.4f}")
            print(f"Coeficiente de Determinación (R2) de SVM: {r2:.4f}")
            return {"MSE": mse, "R2": r2}

    def get_model(self):
        return self.model
