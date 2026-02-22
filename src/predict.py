import joblib
import numpy as np


class FraudPredictor:

    def __init__(self):
        self.model = joblib.load("models/xgboost_model.pkl")
        self.scaler = joblib.load("models/scaler.pkl")

    def predict(self, input_data: dict):

        values = list(input_data.values())
        data = np.array(values).reshape(1, -1)

        # Scale Amount (assuming last column)
        data[:, -1] = self.scaler.transform(data[:, -1].reshape(-1, 1))

        prob = self.model.predict_proba(data)[0][1]
        prediction = int(prob > 0.3)

        return prob, prediction
