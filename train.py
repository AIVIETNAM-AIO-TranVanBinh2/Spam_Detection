import argparse
import math
from pathlib import Path

import joblib

from src.custom_svm import SVM
from src.pipeline import PROJECT_ROOT, prepare

MODEL_PATH = PROJECT_ROOT / "artifacts" / "svm_scratch_trained.pkl"


def main():
    parser = argparse.ArgumentParser(description="Train the scratch SVM model.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--lambda-param", type=float, default=0.01)
    parser.add_argument("--spam-weight", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, _, _, min_values, max_values = prepare()
    model = SVM(learning_rate=args.learning_rate, lambda_param=args.lambda_param, n_iters=args.epochs)
    print(f"Training for {model.n_iters} epochs...")
    model.fit(X_train, y_train, X_val, y_val, spam_weight=args.spam_weight)

    with args.output.open("xb") as file:
        joblib.dump({"model": model, "min_values": min_values, "max_values": max_values}, file)

    print("Best epoch:", model.best_iter_)
    print("Validation accuracy:", model.best_val_acc_)
    print("Saved model:", args.output)


if __name__ == "__main__":
    main()
