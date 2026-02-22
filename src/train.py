from xgboost import XGBClassifier
import joblib
import os


def train_model(X_train, y_train):

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=10,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def save_model(model, scaler):

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/xgboost_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
