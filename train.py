"""Training pipeline for Indonesian Hoax News Classification using TF-IDF + PA-I."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable

import joblib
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

TRAIN_CSV_PATH = Path("Data_latih.csv")
MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "pa1_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def read_csv_flexible(path: Path) -> pd.DataFrame:
    """Read a CSV file trying common encodings (UTF-8 with/without BOM, Latin-1)."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="utf-8", errors="replace")


def resolve_columns(
    df: pd.DataFrame, required: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, str]:
    """Map canonical lowercase column names to actual DataFrame headers."""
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
            f"Kolom tersedia di file: [{available}]"
        )

    for name in optional:
        key = name.strip().lower()
        if key in normalized:
            resolved[key] = normalized[key]

    return resolved


def build_combined_text(
    df: pd.DataFrame, judul_col: str, narasi_col: str
) -> pd.Series:
    """Handle missing values with empty strings and concatenate judul + ' ' + narasi."""
    judul = df[judul_col].fillna("").astype(str)
    narasi = df[narasi_col].fillna("").astype(str)
    return judul + " " + narasi


def format_distribution(series: pd.Series) -> dict[str, int]:
    """Return sorted class counts keyed by stringified class label."""
    counts = series.value_counts().sort_index()
    return {str(int(label)): int(count) for label, count in counts.items()}


def main() -> None:
    if not TRAIN_CSV_PATH.exists():
        print(
            f"[ERROR] File '{TRAIN_CSV_PATH}' tidak ditemukan di direktori kerja "
            f"({Path.cwd()}).\nPastikan 'Data_latih.csv' berada di root folder proyek "
            "sebelum menjalankan train.py."
        )
        sys.exit(1)

    print("=" * 65)
    print("KLASIFIKASI BERITA HOAKS (TF-IDF + PASSIVE-AGGRESSIVE I)")
    print("=" * 65)
    print(f"Memuat dataset latih dari: {TRAIN_CSV_PATH}")

    df = read_csv_flexible(TRAIN_CSV_PATH)
    try:
        cols = resolve_columns(df, required=("judul", "narasi", "label"), optional=("id",))
    except KeyError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    X_text = build_combined_text(df, cols["judul"], cols["narasi"])
    try:
        y = pd.to_numeric(df[cols["label"]], errors="raise").astype(int)
    except (ValueError, TypeError) as exc:
        print(f"[ERROR] Kolom '{cols['label']}' harus berisi nilai numerik 0 atau 1: {exc}")
        sys.exit(1)

    X_train_text, X_val_text, y_train, y_val = train_test_split(
        X_text,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_dist = format_distribution(y_train)
    val_dist = format_distribution(y_val)

    print(f"\nTotal data latih mentah : {len(df):,} baris")
    print(f"Data latih (80%)        : {len(X_train_text):,} baris | Distribusi: {train_dist}")
    print(f"Data validasi (20%)     : {len(X_val_text):,} baris | Distribusi: {val_dist}")

    # Anti data leakage: fit_transform ONLY on training split; transform on validation split
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True,
        norm="l2",
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)

    print(f"\nEkstraksi fitur TF-IDF selesai. Dimensi fitur: {X_train.shape[1]:,} fitur")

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
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
    report_dict = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["0", "1"],
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["0 (Valid/Non-Hoaks)", "1 (Hoaks)"],
        digits=4,
        zero_division=0,
    )

    print(f"\nJumlah epoch aktual hingga konvergen (n_iter_): {int(model.n_iter_)}")

    print("\n--- Confusion Matrix (Data Validasi) ---")
    print(f"True Negative  (TN) [Aktual 0 -> Prediksi 0]: {tn}")
    print(f"False Positive (FP) [Aktual 0 -> Prediksi 1]: {fp}")
    print(f"False Negative (FN) [Aktual 1 -> Prediksi 0]: {fn}")
    print(f"True Positive  (TP) [Aktual 1 -> Prediksi 1]: {tp}")
    print(f"Matriks [[TN, FP], [FN, TP]]: [[{tn}, {fp}], [{fn}, {tp}]]")

    print("\n--- Classification Report (Data Validasi) ---")
    print(report_text)
    print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1 : {macro_f1:.4f} ({macro_f1 * 100:.2f}%)")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics_payload = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train_text)),
            "val_rows": int(len(X_val_text)),
            "train_class_distribution": train_dist,
            "val_class_distribution": val_dist,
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
                "label": "Valid / Non-Hoaks",
                "precision": round(float(report_dict["0"]["precision"]), 6),
                "recall": round(float(report_dict["0"]["recall"]), 6),
                "f1_score": round(float(report_dict["0"]["f1-score"]), 6),
                "support": int(report_dict["0"]["support"]),
            },
            "class_1": {
                "label": "Terindikasi Hoaks",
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

    print("\n--- Artefak Tersimpan ---")
    print(f"Model      : {MODEL_PATH}")
    print(f"Vectorizer : {VECTORIZER_PATH}")
    print(f"Metrik     : {METRICS_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()
