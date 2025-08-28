import pickle

class Guardar:
    def __init__(self, modelos_dict, scaler, encoders, filename="modelos.pkl"):
        """
        modelos_dict: diccionario con los modelos entrenados.
                      Ejemplo: {"RandomForest": rf, "XGBoost": xgb, "SVM": svm}
        scaler: objeto scaler (puede ser None si no se usó)
        encoders: diccionario de LabelEncoders
        filename: nombre del archivo pkl a guardar
        """
        self.modelos_dict = modelos_dict
        self.scaler = scaler
        self.encoders = encoders
        self.filename = filename

    def guardar(self):
        with open(self.filename, "wb") as f:
            pickle.dump({
                "modelos": self.modelos_dict,
                "scaler": self.scaler,
                "encoders": self.encoders
            }, f)