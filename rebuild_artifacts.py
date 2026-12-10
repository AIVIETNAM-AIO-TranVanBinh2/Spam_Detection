from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from src.custom_svm import SVM
from src.data_loader import load_sms_data
from src.extract_dataset_features import extract_dataset_features
from src.feature_scaling import fit_scaler, transform
from src.pipeline import prepare

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train" / "train.tsv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    res = prepare()
    X_train, y_train, X_val, y_val = res[0], res[1], res[2], res[3]

    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_val = np.asarray(X_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.int64)

    # Scaler (Min-Max) tính từ train.tsv để dùng đồng bộ cho SVM scratch và app.py
    train_data = load_sms_data(TRAIN_PATH)
    X_train_raw, _ = extract_dataset_features(train_data)
    min_vals, max_vals = fit_scaler(X_train_raw)

    X_train_scaled = np.asarray(
        transform(X_train, min_vals, max_vals), dtype=np.float64
    )
    X_val_scaled = np.asarray(
        transform(X_val, min_vals, max_vals), dtype=np.float64
    )

    # 1. SVM Scratch (n_iters=10000, lr=0.001, lambda=0.01)
    svm_scratch = SVM(learning_rate=0.001, lambda_param=0.01, n_iters=10000)
    svm_scratch.fit(X_train_scaled, y_train, X_val_scaled, y_val)
    joblib.dump(
        {"model": svm_scratch, "min_values": min_vals, "max_values": max_vals},
        ARTIFACTS_DIR / "svm_scratch.pkl",
    )

    # 2. SVM (scikit-learn)
    svm_sk = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    svm_sk.fit(X_train, y_train)
    joblib.dump(svm_sk, ARTIFACTS_DIR / "svm_sklearn.pkl")

    # 3. Logistic Regression (scikit-learn)
    log_reg = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    log_reg.fit(X_train, y_train)
    joblib.dump(log_reg, ARTIFACTS_DIR / "LogisticRegression_sklearn.pkl")

    # 4. Gaussian Naive Bayes (scikit-learn)
    gnb_clf = GaussianNB()
    gnb_clf.fit(X_train, y_train)
    joblib.dump(gnb_clf, ARTIFACTS_DIR / "GaussianNB_sklearn.pkl")

    # 5. Soft Voting Ensemble (scikit-learn)
    lr_clf = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42
    )
    svm_clf = SVC(
        kernel="linear",
        C=1.0,
        class_weight="balanced",
        probability=True,
        random_state=42,
    )
    voting_soft = VotingClassifier(
        estimators=[("lr", lr_clf), ("svm", svm_clf), ("gnb", GaussianNB())],
        voting="soft",
        weights=[1.0, 1.5, 1.0],
    )
    voting_soft.fit(X_train, y_train)
    joblib.dump(voting_soft, ARTIFACTS_DIR / "voting_soft_sklearn.pkl")

    print(f"Hoàn tất cập nhật .pkl cho {X_train.shape[1]} features.")


if __name__ == "__main__":
    main()