from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

class XGBoostModel:
    def __init__(self, problem_type="binary", num_class=None):
        """
        Inicializa el modelo XGBoost según el tipo de problema.
        problem_type: "binary", "multiclass", "regression"
        num_class: requerido si problem_type="multiclass"
        """
        self.problem_type = problem_type
        self.model = None # Inicializamos el modelo como None

        if problem_type == "binary":
            self.model = XGBClassifier(
                # REMOVED: use_label_encoder=False (Este parámetro ya no es necesario y causa una advertencia)
                eval_metric="logloss",
                # base_score=0.5, # base_score es típicamente el valor inicial para todas las predicciones.
                                  # En la mayoría de los casos, dejarlo en su valor por defecto (0.5) es correcto,
                                  # o incluso omitirlo para que XGBoost decida.
                random_state=42
            )
        elif problem_type == "multiclass":
            if num_class is None:
                raise ValueError("Debes especificar num_class para problemas multiclase.")
            self.model = XGBClassifier(
                # REMOVED: use_label_encoder=False
                eval_metric="mlogloss",
                num_class=num_class,
                objective="multi:softmax",
                random_state=42
            )
        elif problem_type == "regression":
            self.model = XGBRegressor(
                objective="reg:squarederror",
                random_state=42
            )
        else:
            raise ValueError("problem_type debe ser 'binary', 'multiclass' o 'regression'.")

    def entrenar(self, X_train, y_train):
        """
        Entrena el modelo XGBoost con los datos proporcionados.
        """
        if self.model is None:
            raise RuntimeError("El modelo XGBoost no se inicializó correctamente.")
        print(f"Entrenando modelo XGBoost para {self.problem_type}...")
        self.model.fit(X_train, y_train)
        print("Entrenamiento de XGBoost completado.")

    def evaluar(self, X_test, y_test):
        """
        Evalúa el rendimiento del modelo entrenado.
        """
        if self.model is None:
            raise RuntimeError("El modelo XGBoost no está entrenado o inicializado.")
        
        print(f"Evaluando modelo XGBoost para {self.problem_type}...")
        if self.problem_type in ["binary", "multiclass"]:
            y_pred = self.model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            try:
                proba = self.model.predict_proba(X_test)[:, 1]
            except Exception:
                proba = None
            # classification_report a diccionario para fácil manejo
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            print(f"Precisión (Accuracy) de XGBoost: {acc:.4f}")
            print("Reporte de Clasificación:")
            print(classification_report(y_test, y_pred)) # Imprimir para legibilidad en la consola
            return {"accuracy": acc, "report": report, "y_pred": y_pred, "y_proba": proba}
            #return {"accuracy": acc, "report": report}
        elif self.problem_type == "regression":
            y_pred = self.model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            print(f"Error Cuadrático Medio (MSE) de XGBoost: {mse:.4f}")
            print(f"Coeficiente de Determinación (R2) de XGBoost: {r2:.4f}")
            return {"MSE": mse, "R2": r2}
    
    def get_model(self):
        """
        Retorna el objeto del modelo XGBoost entrenado.
        """
        if self.model is None:
            print("Advertencia: Se está intentando obtener un modelo que no ha sido entrenado o inicializado.")
        return self.model