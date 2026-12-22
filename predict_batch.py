"""Batch prediction script for Data_uji.csv using the trained TF-IDF + PA-I model."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

from train import (
    MODEL_PATH,
    VECTORIZER_PATH,
    build_combined_text,
    read_csv_flexible,
    resolve_columns,
)

TEST_CSV_PATH = Path("Data_uji.csv")
OUTPUT_CSV_PATH = Path("hasil_prediksi_uji.csv")

LABEL_MAP = {
    0: "Valid / Non-Hoaks",
    1: "Terindikasi Hoaks",
}


def main() -> None:
    missing_artifacts = [
        str(p) for p in (MODEL_PATH, VECTORIZER_PATH) if not p.exists()
    ]
    if missing_artifacts:
        print(
            "[ERROR] Artefak model belum ditemukan: "
            f"{', '.join(missing_artifacts)}.\n"
            "Jalankan 'python train.py' terlebih dahulu untuk melatih dan menyimpan model."
        )
        sys.exit(1)

    if not TEST_CSV_PATH.exists():
        print(
            f"[ERROR] File '{TEST_CSV_PATH}' tidak ditemukan di direktori kerja "
            f"({Path.cwd()}).\nPastikan 'Data_uji.csv' berada di root folder proyek "
            "sebelum menjalankan predict_batch.py."
        )
        sys.exit(1)

    print("=" * 65)
    print("PREDIKSI BATCH DATA UJI (TF-IDF + PASSIVE-AGGRESSIVE I)")
    print("=" * 65)

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    df_test = read_csv_flexible(TEST_CSV_PATH)
    try:
        cols = resolve_columns(df_test, required=("judul", "narasi"), optional=("id", "label"))
    except KeyError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    X_test_text = build_combined_text(df_test, cols["judul"], cols["narasi"])
    X_test = vectorizer.transform(X_test_text)

    predictions = model.predict(X_test).astype(int)
    decision_scores = model.decision_function(X_test).astype(float)

    df_result = df_test.copy()
    df_result["prediksi_label"] = predictions
    df_result["keterangan_prediksi"] = [LABEL_MAP.get(int(p), str(p)) for p in predictions]
    df_result["decision_score"] = decision_scores.round(6)

    df_result.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")

    n_total = len(df_result)
    n_hoax = int((predictions == 1).sum())
    n_valid = int((predictions == 0).sum())

    print(f"File masukan          : {TEST_CSV_PATH} ({n_total:,} baris)")
    print(f"Prediksi Kelas 0      : {n_valid:,} berita (Valid / Non-Hoaks)")
    print(f"Prediksi Kelas 1      : {n_hoax:,} berita (Terindikasi Hoaks)")
    print(f"Hasil disimpan ke     : {OUTPUT_CSV_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()
