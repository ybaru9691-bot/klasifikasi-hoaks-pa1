"""Machine Learning engine for Indonesian Hoax Classification (TF-IDF + PA-I)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "pa1_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

LABEL_MAP: dict[int, str] = {
    0: "Valid / Non-Hoaks",
    1: "Terindikasi Hoaks",
}


def read_csv_flexible(source: Path | BytesIO | Any) -> pd.DataFrame:
    """Read a CSV path or file-like buffer trying common text encodings."""
    raw_bytes: bytes | None = None
    if not isinstance(source, (str, Path)):
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            if raw_bytes is not None:
                return pd.read_csv(BytesIO(raw_bytes), encoding=encoding)
            return pd.read_csv(source, encoding=encoding)
        except UnicodeDecodeError:
            continue

    if raw_bytes is not None:
        return pd.read_csv(BytesIO(raw_bytes), encoding="utf-8", errors="replace")
    return pd.read_csv(source, encoding="utf-8", errors="replace")


def read_tabular_file(source: Path | Any, filename: str | None = None) -> pd.DataFrame:
    """Read CSV or Excel (.xlsx/.xls) file into a DataFrame."""
    name = filename or (source.name if hasattr(source, "name") else str(source))
    ext = Path(name).suffix.lower()

    if ext in (".xlsx", ".xls"):
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_excel(source, engine="openpyxl" if ext == ".xlsx" else None)
    if ext == ".csv":
        return read_csv_flexible(source)
    raise ValueError(f"Format file tidak didukung: '{ext}'. Gunakan .csv atau .xlsx.")


def resolve_columns(
    df: pd.DataFrame, required: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, str]:
    """Map canonical lowercase column names to actual DataFrame column names."""
    normalized = {str(col).strip().lower(): str(col) for col in df.columns}
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for name in required:
        key = name.strip().lower()
        if key in normalized:
            resolved[key] = normalized[key]
        else:
            missing.append(name)

    if missing:
        available = ", ".join(map(str, df.columns))
        raise KeyError(
            f"Kolom wajib tidak ditemukan: {', '.join(missing)}. "
            f"Kolom tersedia: [{available}]"
        )

    for name in optional:
        key = name.strip().lower()
        if key in normalized:
            resolved[key] = normalized[key]

    return resolved


def build_combined_text(
    df: pd.DataFrame, judul_col: str, narasi_col: str
) -> pd.Series:
    """Replace missing values with empty strings and combine judul + ' ' + narasi."""
    judul = df[judul_col].fillna("").astype(str)
    narasi = df[narasi_col].fillna("").astype(str)
    return judul + " " + narasi


def _format_distribution(series: pd.Series) -> dict[str, int]:
    """Return sorted class counts keyed by stringified label."""
    counts = series.value_counts().sort_index()
    return {str(int(label)): int(count) for label, count in counts.items()}


def model_artifacts_exist() -> bool:
    """Return True if trained model and TF-IDF vectorizer files exist."""
    return MODEL_PATH.exists() and VECTORIZER_PATH.exists()


def load_model_artifacts() -> tuple[SGDClassifier, TfidfVectorizer]:
    """Load saved PA-I classifier and TF-IDF vectorizer from disk."""
    if not model_artifacts_exist():
        raise FileNotFoundError(
            "Artefak model belum ditemukan. Silakan latih model PA-I terlebih dahulu."
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def load_metrics() -> dict[str, Any] | None:
    """Load saved validation metrics JSON if available."""
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def train_from_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Train TF-IDF + PA-I model from a DataFrame, save artifacts, and return metrics."""
    if df.empty:
        raise ValueError("Dataset latih kosong. Tambahkan atau impor data terlebih dahulu.")

    cols = resolve_columns(df, required=("judul", "narasi", "label"))
    X_text = build_combined_text(df, cols["judul"], cols["narasi"])

    labels_numeric = pd.to_numeric(df[cols["label"]], errors="coerce")
    if labels_numeric.isna().any() or (~labels_numeric.isin([0, 1])).any():
        raise ValueError("Kolom 'label' harus berisi nilai 0 atau 1 pada seluruh baris.")
    y = labels_numeric.astype(int)

    class_counts = y.value_counts()
    if len(class_counts) < 2:
        raise ValueError(
            "Dataset latih harus memiliki kedua kelas (0 dan 1) untuk pelatihan model."
        )
    if (class_counts < 2).any():
        raise ValueError(
            "Setiap kelas (0 dan 1) minimal harus memiliki 2 data untuk stratified split."
        )
    if len(df) < 10:
        raise ValueError(
            f"Jumlah data latih terlalu sedikit ({len(df)} baris). Minimal dibutuhkan 10 baris data."
        )

    X_train_text, X_val_text, y_train, y_val = train_test_split(
        X_text,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True,
        norm="l2",
    )
    # Anti data leakage: fit_transform ONLY on training split
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)

    model = SGDClassifier(
        loss="hinge",
        penalty=None,
        learning_rate="pa1",
        eta0=1.0,
        max_iter=1000,
        tol=0.001,
        shuffle=True,
        random_state=RANDOM_STATE,
        fit_intercept=True,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    accuracy = float(accuracy_score(y_val, y_pred))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    report_dict = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["0", "1"],
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics_payload: dict[str, Any] = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train_text)),
            "val_rows": int(len(X_val_text)),
            "train_class_distribution": _format_distribution(y_train),
            "val_class_distribution": _format_distribution(y_val),
            "num_tfidf_features": int(X_train.shape[1]),
        },
        "training": {
            "algorithm": "SGDClassifier (PA-I)",
            "loss": "hinge",
            "penalty": None,
            "learning_rate": "pa1",
            "eta0": 1.0,
            "max_iter": 1000,
            "tol": 0.001,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "fit_intercept": True,
            "n_iter": int(model.n_iter_),
        },
        "vectorizer": {
            "ngram_range": [1, 2],
            "max_features": 10000,
            "sublinear_tf": True,
            "norm": "l2",
        },
        "evaluation": {
            "accuracy": round(accuracy, 6),
            "macro_f1": round(macro_f1, 6),
            "class_0": {
                "label": LABEL_MAP[0],
                "precision": round(float(report_dict["0"]["precision"]), 6),
                "recall": round(float(report_dict["0"]["recall"]), 6),
                "f1_score": round(float(report_dict["0"]["f1-score"]), 6),
                "support": int(report_dict["0"]["support"]),
            },
            "class_1": {
                "label": LABEL_MAP[1],
                "precision": round(float(report_dict["1"]["precision"]), 6),
                "recall": round(float(report_dict["1"]["recall"]), 6),
                "f1_score": round(float(report_dict["1"]["f1-score"]), 6),
                "support": int(report_dict["1"]["support"]),
            },
            "confusion_matrix": {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "matrix": [[tn, fp], [fn, tp]],
            },
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    return metrics_payload


def _extract_row_top_features(
    row_csr: Any,
    feature_names: np.ndarray,
    weights: np.ndarray,
    top_k: int,
) -> list[dict[str, Any]]:
    """Compute top contributing TF-IDF features for a single CSR matrix row."""
    indices = row_csr.indices
    tfidf_values = row_csr.data
    if len(indices) == 0:
        return []

    contribs = weights[indices] * tfidf_values
    order = np.argsort(np.abs(contribs))[::-1][:top_k]

    features: list[dict[str, Any]] = []
    for pos in order:
        idx = int(indices[pos])
        tfidf_val = float(tfidf_values[pos])
        weight = float(weights[idx])
        contribution = float(contribs[pos])
        features.append(
            {
                "Fitur (Kata / Frasa)": str(feature_names[idx]),
                "Bobot TF-IDF": round(tfidf_val, 4),
                "Bobot Model (w)": round(weight, 4),
                "Kontribusi (w * x)": round(contribution, 4),
                "Arah Pengaruh": (
                    "Mendorong Hoaks (1)"
                    if contribution > 0
                    else "Mendorong Non-Hoaks (0)"
                ),
            }
        )
    return features


def predict_single(judul: str, narasi: str, top_k: int = 12) -> dict[str, Any]:
    """Predict hoax class, decision score, and top TF-IDF features for one news item."""
    clean_judul = "" if judul is None else str(judul).strip()
    clean_narasi = "" if narasi is None else str(narasi).strip()
    if not clean_judul and not clean_narasi:
        raise ValueError("Minimal Judul atau Narasi harus diisi sebelum melakukan prediksi.")

    model, vectorizer = load_model_artifacts()
    combined_text = f"{clean_judul} {clean_narasi}".strip()
    x_vec = vectorizer.transform([combined_text]).tocsr()

    pred_label = int(model.predict(x_vec)[0])
    decision_score = float(model.decision_function(x_vec)[0])
    intercept = float(model.intercept_[0])

    feature_names = vectorizer.get_feature_names_out()
    weights = model.coef_[0]
    top_features = _extract_row_top_features(x_vec[0], feature_names, weights, top_k)

    return {
        "judul": clean_judul,
        "narasi": clean_narasi,
        "prediksi_label": pred_label,
        "keterangan": LABEL_MAP.get(pred_label, str(pred_label)),
        "decision_score": decision_score,
        "intercept": intercept,
        "top_features": top_features,
    }


def predict_batch_df(df: pd.DataFrame, top_k_features: int = 5) -> pd.DataFrame:
    """Predict hoax classes and top features for all rows in a DataFrame."""
    if df.empty:
        raise ValueError("Data uji kosong. Tidak ada baris untuk diprediksi.")

    model, vectorizer = load_model_artifacts()
    cols = resolve_columns(df, required=("judul", "narasi"))

    X_text = build_combined_text(df, cols["judul"], cols["narasi"])
    X_vec = vectorizer.transform(X_text).tocsr()

    predictions = model.predict(X_vec).astype(int)
    decision_scores = model.decision_function(X_vec).astype(float)

    feature_names = vectorizer.get_feature_names_out()
    weights = model.coef_[0]

    top_feature_summaries: list[str] = []
    for row_idx in range(X_vec.shape[0]):
        row_top = _extract_row_top_features(
            X_vec[row_idx], feature_names, weights, top_k_features
        )
        summary = ", ".join(
            f"{item['Fitur (Kata / Frasa)']} ({item['Kontribusi (w * x)']:+.3f})"
            for item in row_top
        )
        top_feature_summaries.append(summary if summary else "-")

    result_df = pd.DataFrame(
        {
            "judul": df[cols["judul"]].fillna("").astype(str).str.strip(),
            "narasi": df[cols["narasi"]].fillna("").astype(str).str.strip(),
            "prediksi_label": predictions,
            "keterangan": [LABEL_MAP.get(int(p), str(p)) for p in predictions],
            "decision_score": np.round(decision_scores, 6),
            "top_fitur": top_feature_summaries,
        }
    )
    return result_df
