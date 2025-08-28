from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

class RandomForestModel:
    def __init__(self, problem_type="binary", n_estimators=100):
        """
        Inicializa el modelo RandomForest según el tipo de problema.
        problem_type: "binary", "multiclass", "regression"
        n_estimators: número de árboles en el bosque
        """
        self.problem_type = problem_type
        self.model = None

        if problem_type == "binary":
            self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        elif problem_type == "multiclass":
            self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        elif problem_type == "regression":
            self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
        else:
            raise ValueError("problem_type debe ser 'binary', 'multiclass' o 'regression'.")

    def entrenar(self, X_train, y_train):
        """
        Entrena el modelo RandomForest con los datos proporcionados.
        """
        if self.model is None:
            raise RuntimeError("El modelo RandomForest no se inicializó correctamente.")
        print(f"Entrenando modelo RandomForest para {self.problem_type}...")
        self.model.fit(X_train, y_train)
        print("Entrenamiento de RandomForest completado.")

    def evaluar(self, X_test, y_test):
        """
        Evalúa el rendimiento del modelo entrenado.
        """
        if self.model is None:
            raise RuntimeError("El modelo RandomForest no está entrenado o inicializado.")
        
        print(f"Evaluando modelo RandomForest para {self.problem_type}...")
        if self.problem_type in ["binary", "multiclass"]:
            y_pred = self.model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            try:
                proba = self.model.predict_proba(X_test)[:, 1]
            except Exception:
                proba = None
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            print(f"Precisión (Accuracy) de RandomForest: {acc:.4f}")
            print("Reporte de Clasificación:")
            print(classification_report(y_test, y_pred)) # Imprimir para legibilidad
            return {"accuracy": acc, "report": report, "y_pred": y_pred, "y_proba": proba}
            #return {"accuracy": acc, "report": report}
        elif self.problem_type == "regression":
            y_pred = self.model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            print(f"Error Cuadrático Medio (MSE) de RandomForest: {mse:.4f}")
            print(f"Coeficiente de Determinación (R2) de RandomForest: {r2:.4f}")
            return {"MSE": mse, "R2": r2}

    def get_model(self):
        """
        Retorna el objeto del modelo RandomForest entrenado.
        """
        return self.model
