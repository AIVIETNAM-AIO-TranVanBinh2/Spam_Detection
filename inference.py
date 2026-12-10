import argparse
from pathlib import Path

import joblib

from src.data_loader import load_sms_data
from src.extract_dataset_features import extract_dataset_features
from src.feature_extraction import extract_features
from src.feature_scaling import fit_scaler, transform
from src.pipeline import PROJECT_ROOT


def inference(text, model):
    if isinstance(model, dict):
        min_values, max_values = model["min_values"], model["max_values"]
        model = model["model"]
    else:
        train_data = load_sms_data(PROJECT_ROOT / "data" / "train" / "train.tsv")
        X_train, _ = extract_dataset_features(train_data)
        min_values, max_values = fit_scaler(X_train)

    features = extract_features(text.strip())
    scaled_features = transform([features], min_values, max_values)
    return {0: "ham", 1: "spam"}[model.predict(scaled_features)[0]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an SMS with a trained SVM.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--text")
    args = parser.parse_args()

    text = args.text if args.text is not None else input("SMS: ")
    print(inference(text, model=joblib.load(args.model_path)))
