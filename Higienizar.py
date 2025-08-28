import pandas as pd
import unicodedata
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def _strip_accents(s: str) -> str:
    return ''.join(
        c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)
    )

class Higienizar:
    def __init__(self, filename):
        # lee CSV y prepara estructura
        self.filename = filename
        self.df = pd.read_csv(filename, encoding="latin-1")
        self.encoders = {}  # <-- aquí se almacenan los LabelEncoders por columna

    def preparar_datos(self):
        df = self.df.copy()

        # 1) limpiar nombres de columnas
        df.columns = df.columns.str.strip()

        # 2) normalizar target "Abandono" -> {0,1} de forma robusta
        #    (acepta sí/si/sí/true/1)
        def _to_bin(x):
            if pd.isna(x):
                return 0
            s = str(x).strip().lower()
            s = _strip_accents(s)
            return 1 if s in {"si", "sí", "1", "true", "t", "yes", "y"} else 0

        if "Abandono" not in df.columns:
            raise ValueError("No se encontró la columna objetivo 'Abandono' en el dataset.")

        df["Abandono"] = df["Abandono"].apply(_to_bin)

        # 3) features
        X = df.drop("Abandono", axis=1)

        # 3.1 opcional: quitar columnas que no quieras usar
        if "STATUS FINAL DE INCORPORACIÓN TESCHI" in X.columns:
            X = X.drop(columns=["STATUS FINAL DE INCORPORACIÓN TESCHI"])

        # 3.2 convertir posibles números en texto a numérico
        for col in X.columns:
            if X[col].dtype == "object":
                # intenta convertir a numérico (si no se puede, se deja como texto)
                X[col] = pd.to_numeric(X[col].astype(str).str.replace(",", "."),
                                       errors="ignore")

        # 3.3 rellenar nulos
        for col in X.columns:
            if X[col].dtype == "object":
                X[col] = X[col].fillna("")
            else:
                X[col] = X[col].fillna(0)

        # 4) codificar texto con LabelEncoder y GUARDAR encoders
        self.encoders = {}
        for col in X.columns:
            if X[col].dtype == "object":
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str).str.strip())
                self.encoders[col] = le

        y = df["Abandono"]

        # 5) split (estratificado por desbalance)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # 6) escalado (SVM lo requiere; RF/XGB no, pero no hace daño)
        scaler = StandardScaler()
        # MUY IMPORTANTE: fit sobre DataFrame para conservar feature_names_in_
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler
