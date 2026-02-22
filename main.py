from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train import train_model, save_model
from src.evaluate import evaluate_model


def main():

    df = load_data("data/raw/creditcard.csv")

    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    model = train_model(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model, scaler)


if __name__ == "__main__":
    main()
