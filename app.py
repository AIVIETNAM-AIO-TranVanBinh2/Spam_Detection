from pathlib import Path
import pickle
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_loader import load_sms_data
from src.extract_dataset_features import extract_dataset_features
from src.feature_extraction import extract_features
from src.feature_scaling import fit_scaler, transform

ARTIFACTS_DIR = BASE_DIR / "artifacts"
TRAIN_DATA_PATH = BASE_DIR / "data" / "train" / "train.tsv"

MODEL_FILES = {
    "SVM (Scratch - src/custom_svm.py)": "svm_scratch.pkl",
    "SVM Weighted (Scratch)": "svm_weighted.pkl",
    "SVM (scikit-learn)": "svm_sklearn.pkl",
    "Logistic Regression (scikit-learn)": "LogisticRegression_sklearn.pkl",
    "Gaussian Naive Bayes (scikit-learn)": "GaussianNB_sklearn.pkl",
    "Soft Voting Ensemble (scikit-learn)": "voting_soft_sklearn.pkl",
}

st.set_page_config(page_title="Spam Detection", page_icon="💬", layout="wide")


def _load_pickle(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


@st.cache_resource
def load_models() -> dict:
    models = {}
    for label, filename in MODEL_FILES.items():
        path = ARTIFACTS_DIR / filename
        if not path.exists():
            models[label] = {"error": f"Không tìm thấy: {path.name}"}
            continue
        try:
            obj = _load_pickle(path)
            if isinstance(obj, dict) and "model" in obj:
                bundle = dict(obj)
            else:
                bundle = {"model": obj}
            models[label] = bundle
        except Exception as exc:
            models[label] = {"error": str(exc)}
    return models


@st.cache_resource
def get_default_scaler_params():
    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {TRAIN_DATA_PATH} để tính scaler mặc định."
        )
    train_data = load_sms_data(TRAIN_DATA_PATH)
    X_train_raw, _ = extract_dataset_features(train_data)
    return fit_scaler(X_train_raw)


def _has_embedded_scaler(bundle: dict) -> bool:
    return (
        ("min_values" in bundle and "max_values" in bundle)
        or ("min_vals" in bundle and "max_vals" in bundle)
    )


def _resolve_scaler_params(bundle: dict):
    if "min_values" in bundle and "max_values" in bundle:
        return bundle["min_values"], bundle["max_values"]
    if "min_vals" in bundle and "max_vals" in bundle:
        return bundle["min_vals"], bundle["max_vals"]
    return get_default_scaler_params()


def prepare_inference_features(messages: list[str], bundle: dict) -> np.ndarray:
    min_vals, max_vals = _resolve_scaler_params(bundle)
    X_raw = [extract_features(msg) for msg in messages]
    X_scaled = np.asarray(transform(X_raw, min_vals, max_vals), dtype=np.float64)
    return np.atleast_2d(X_scaled)


def format_label(pred_val) -> str:
    if isinstance(pred_val, (bool, np.bool_)):
        is_spam = bool(pred_val)
    elif isinstance(pred_val, str):
        is_spam = pred_val.strip().lower() in {"spam", "1", "true"}
    else:
        is_spam = int(pred_val) == 1
    return "SPAM" if is_spam else "HAM"


def predict_one(bundle: dict, message: str):
    model = bundle["model"]
    X_proc = prepare_inference_features([message], bundle)
    pred_item = np.ravel(model.predict(X_proc))[0]
    label = format_label(pred_item)

    score = "N/A"
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X_proc)[0], dtype=float)
            score = f"P(max)={float(np.max(proba)):.4f}"
        except Exception:
            pass
    elif hasattr(model, "decision_function"):
        try:
            margin = float(np.ravel(model.decision_function(X_proc))[0])
            score = f"Score={margin:+.4f}"
        except Exception:
            pass
    elif hasattr(model, "w") and hasattr(model, "b") and model.w is not None and model.b is not None:
        try:
            margin = float(np.ravel(np.dot(X_proc, model.w) - model.b)[0])
            score = f"Score={margin:+.4f}"
        except Exception:
            pass

    return label, str(pred_item), score


def predict_batch(bundle: dict, messages: list[str]) -> list[str]:
    model = bundle["model"]
    X_proc = prepare_inference_features(messages, bundle)
    raw_preds = np.ravel(model.predict(X_proc))
    return [format_label(item) for item in raw_preds]


def main():
    st.title("💬 Phân loại tin nhắn Spam / Ham")
    st.caption("Nhập đoạn tin nhắn hoặc tải file `.txt` để kiểm tra ngay.")

    for key, val in {
        "single_rows": None,
        "batch_df": None,
        "text_key": 0,
        "file_key": 0,
    }.items():
        st.session_state.setdefault(key, val)

    models = load_models()
    valid_models = {k: v for k, v in models.items() if "model" in v}

    st.sidebar.header("Tùy chọn")
    mode = st.sidebar.radio("Chế độ dự đoán", ["So sánh tất cả mô hình", "Chọn 1 mô hình"])
    selected_model = (
        st.sidebar.selectbox("Mô hình", list(valid_models.keys()))
        if mode == "Chọn 1 mô hình" and valid_models
        else None
    )

    with st.sidebar.expander("Trạng thái mô hình", expanded=False):
        for name, bundle in models.items():
            if "model" in bundle:
                suffix = " (kèm scaler)" if _has_embedded_scaler(bundle) else " (scaler từ train.tsv)"
                st.success(f"✔ {name}{suffix}")
            else:
                st.error(f"✖ {name}: {bundle.get('error', 'Lỗi')}")

    if not valid_models:
        st.warning("Chưa tìm thấy mô hình nào trong thư mục `artifacts/`.")
        return

    targets = (
        list(valid_models.items())
        if mode == "So sánh tất cả mô hình"
        else [(selected_model, valid_models[selected_model])]
    )

    tab_text, tab_file = st.tabs(["✍️ Nhập tin nhắn", "📄 Tải file `.txt`"])

    with tab_text:
        msg_input = st.text_area(
            "Nhập nội dung tin nhắn",
            height=130,
            key=f"msg_{st.session_state['text_key']}",
            placeholder="Gõ hoặc dán nội dung tin nhắn vào đây...",
        )

        c1, c2 = st.columns(2)
        run_btn = c1.button("🚀 Dự đoán", type="primary", use_container_width=True)
        reset_btn = c2.button("🔄 Reset kết quả", use_container_width=True)

        if reset_btn:
            st.session_state["single_rows"] = None
            st.session_state["text_key"] += 1
            st.rerun()

        if run_btn:
            cleaned = msg_input.strip()
            if not cleaned:
                st.warning("Bạn chưa nhập nội dung tin nhắn.")
            else:
                rows = []
                for name, bundle in targets:
                    try:
                        lbl, raw_out, score = predict_one(bundle, cleaned)
                        rows.append({
                            "Mô hình": name,
                            "Kết luận": lbl,
                            "Raw Output": raw_out,
                            "Điểm / Xác suất": score,
                        })
                    except Exception as exc:
                        rows.append({
                            "Mô hình": name,
                            "Kết luận": "LỖI",
                            "Raw Output": str(exc),
                            "Điểm / Xác suất": "N/A",
                        })
                st.session_state["single_rows"] = rows

        if st.session_state["single_rows"] is not None:
            rows = st.session_state["single_rows"]
            st.subheader("Kết quả")
            if len(rows) == 1:
                m1, m2, m3 = st.columns(3)
                m1.metric("Mô hình", rows[0]["Mô hình"])
                m2.metric("Kết luận", rows[0]["Kết luận"])
                m3.metric("Điểm / Xác suất", rows[0]["Điểm / Xác suất"])
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_file:
        uploaded = st.file_uploader(
            "Chọn file `.txt` (mỗi dòng 1 tin nhắn)",
            type=["txt"],
            key=f"file_{st.session_state['file_key']}",
        )
        batch_model = st.selectbox("Mô hình phân loại file", list(valid_models.keys()), key="batch_model")

        if uploaded is not None:
            content = None
            for enc in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    content = uploaded.getvalue().decode(enc)
                    break
                except UnicodeDecodeError:
                    continue

            if content is None:
                st.error("Không đọc được file `.txt`.")
            else:
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                st.info(f"Đã nhận **{len(lines)}** tin nhắn từ `{uploaded.name}`.")

                b1, b2 = st.columns(2)
                b_run = b1.button("📦 Phân loại file `.txt`", type="primary", use_container_width=True)
                b_reset = b2.button("🔄 Reset kết quả file", use_container_width=True)

                if b_reset:
                    st.session_state["batch_df"] = None
                    st.session_state["file_key"] += 1
                    st.rerun()

                if lines and b_run:
                    try:
                        preds = predict_batch(valid_models[batch_model], lines)
                        st.session_state["batch_df"] = pd.DataFrame(
                            {
                                "STT": range(1, len(lines) + 1),
                                "Tin nhắn": lines,
                                "Kết quả": preds,
                            }
                        )
                    except Exception as exc:
                        st.error(f"Lỗi khi xử lý file `.txt`: {exc}")

        if st.session_state["batch_df"] is not None:
            df_res = st.session_state["batch_df"]
            preds = df_res["Kết quả"].tolist()
            spam_cnt = sum(1 for p in preds if p == "SPAM")
            ham_cnt = len(preds) - spam_cnt

            s1, s2, s3 = st.columns(3)
            s1.metric("Tổng tin nhắn", len(preds))
            s2.metric("SPAM", spam_cnt)
            s3.metric("HAM", ham_cnt)

            st.dataframe(df_res, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Tải kết quả (.csv)",
                data=df_res.to_csv(index=False).encode("utf-8-sig"),
                file_name="spam_predictions.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()