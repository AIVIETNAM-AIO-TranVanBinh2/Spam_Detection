from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from src.custom_svm import SVM
from src.pipeline import prepare
from src.metrics import conf_matrix, spam_metrics


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def main():

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load preprocessed datasets
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        min_vals, max_vals
    ) = prepare()

    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)

    X_val = np.asarray(X_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.int64)

    X_test = np.asarray(X_test, dtype=np.float64)
    y_test = np.asarray(y_test, dtype=np.int64)

    assert X_train.shape[1] == 6

    models = {}

    # 2. Original SVM
    print("Training Original SVM...")

    svm_scratch = SVM(
        learning_rate=0.001,
        lambda_param=0.01,
        n_iters=100
    )

    svm_scratch.fit(
        X_train, y_train,
        X_val, y_val,
        spam_weight=1.0
    )

    models["svm_scratch"] = svm_scratch

    # 3. Weighted SVM
    print("Training Weighted SVM...")

    svm_weighted = SVM(
        learning_rate=0.01,
        lambda_param=0.001,
        n_iters=100
    )

    svm_weighted.fit(
        X_train, y_train,
        X_val, y_val,
        spam_weight=5.0
    )

    models["svm_weighted"] = svm_weighted

    # 4. Scikit-learn SVM
    print("Training Scikit-learn SVM...")

    svm_sk = SVC(
        kernel="linear",
        C=1.0,
        probability=True,
        random_state=42
    )

    svm_sk.fit(X_train, y_train)

    models["svm_sklearn"] = svm_sk

    # 5. Logistic Regression
    print("Training Logistic Regression...")

    log_reg = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42
    )

    log_reg.fit(X_train, y_train)

    models["LogisticRegression_sklearn"] = log_reg

    # 6. Gaussian Naive Bayes
    print("Training Gaussian Naive Bayes...")

    gnb = GaussianNB()
    gnb.fit(X_train, y_train)

    models["GaussianNB_sklearn"] = gnb

    # 7. Soft Voting Ensemble
    print("Training Soft Voting Ensemble...")

    lr_clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

    svm_clf = SVC(
        kernel="linear",
        C=1.0,
        class_weight="balanced",
        probability=True,
        random_state=42
    )

    voting_soft = VotingClassifier(
        estimators=[
            ("lr", lr_clf),
            ("svm", svm_clf),
            ("gnb", GaussianNB())
        ],
        voting="soft",
        weights=[1.0, 1.5, 1.0]
    )

    voting_soft.fit(X_train, y_train)

    models["voting_soft_sklearn"] = voting_soft

    # 8. Save all trained models
    print("\nSaving model artifacts...")

    for name, model in models.items():

        artifact = {
            "model": model,
            "min_values": min_vals,
            "max_values": max_vals
        }

        path = ARTIFACTS_DIR / f"{name}.pkl"

        joblib.dump(artifact, path)

        print(f"[SAVED] {path.name}")

    # 9. Evaluate all models
    results = []

    for split_name, X, y in [
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test)
    ]:

        for name, model in models.items():

            predictions = model.predict(X)

            cm = conf_matrix(y, predictions)
            metrics = spam_metrics(cm)

            tn, fp = cm[0]
            fn, tp = cm[1]

            precision = (
                tp / (tp + fp)
                if tp + fp > 0 else 0
            )

            results.append({
                "Dataset": split_name,
                "Model": name,
                "Accuracy (%)": metrics["Acc%"],
                "Precision (%)": round(precision * 100, 2),
                "Recall (%)": metrics["SC%"],
                "F1": metrics["F1"],
                "MCC": metrics["MCC"],
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp
            })

    results_df = pd.DataFrame(results)

    print("\n===== VALIDATION RESULTS =====")

    print(
        results_df[
            results_df["Dataset"] == "Validation"
        ].to_string(index=False)
    )

    print("\n===== TEST RESULTS =====")

    print(
        results_df[
            results_df["Dataset"] == "Test"
        ].to_string(index=False)
    )

    results_df.to_csv(
        BASE_DIR / "model_comparison.csv",
        index=False
    )

    print("\nAll models rebuilt successfully!")
    print("Number of features:", X_train.shape[1])


if __name__ == "__main__":
    main()