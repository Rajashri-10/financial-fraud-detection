from fastapi import FastAPI
from src.predict import FraudPredictor

app = FastAPI(title="Fraud Detection API")

predictor = FraudPredictor()


@app.post("/predict")
def predict(transaction: dict):

    probability, prediction = predictor.predict(transaction)

    return {
        "fraud_probability": float(probability),
        "prediction": prediction
    }
