"""SQLite database management module for the Indonesian Hoax Classification System."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

DB_PATH = Path("hoaks_system.db")


@contextmanager
def get_connection(db_path: str | Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield an open SQLite connection with Row factory enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_latih (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                judul TEXT NOT NULL,
                narasi TEXT NOT NULL,
                label INTEGER NOT NULL CHECK(label IN (0, 1)),
                sumber TEXT NOT NULL DEFAULT 'Manual',
                created_at TIMESTAMP DEFAULT (datetime('now', 'localtime'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS riwayat_prediksi (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                judul TEXT NOT NULL,
                narasi TEXT NOT NULL,
                prediksi_label INTEGER NOT NULL CHECK(prediksi_label IN (0, 1)),
                keterangan TEXT NOT NULL,
                decision_score REAL NOT NULL,
                created_at TIMESTAMP DEFAULT (datetime('now', 'localtime'))
            )
            """
        )


def _validate_label(label: int) -> int:
    """Ensure label is strictly integer 0 or 1."""
    try:
        val = int(label)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Label harus berupa angka 0 atau 1, diterima: {label!r}") from exc
    if val not in (0, 1):
        raise ValueError(f"Label harus bernilai 0 atau 1, diterima: {val}")
    return val


def _resolve_case_insensitive_columns(
    df: pd.DataFrame, required: tuple[str, ...]
) -> dict[str, str]:
    """Map required lowercase column names to actual DataFrame column names."""
    normalized = {str(col).strip().lower(): str(col) for col in df.columns}
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for req in required:
        key = req.strip().lower()
        if key in normalized:
            resolved[key] = normalized[key]
        else:
            missing.append(req)

    if missing:
        available = ", ".join(map(str, df.columns))
        raise KeyError(
            f"Kolom wajib tidak ditemukan: {', '.join(missing)}. "
            f"Kolom tersedia: [{available}]"
        )
    return resolved


def insert_dataset_row(
    judul: str,
    narasi: str,
    label: int,
    sumber: str = "Manual",
    db_path: str | Path = DB_PATH,
) -> int:
    """Insert a single training news record into dataset_latih and return its ID."""
    init_db(db_path)
    clean_judul = "" if judul is None else str(judul).strip()
    clean_narasi = "" if narasi is None else str(narasi).strip()
    if not clean_judul and not clean_narasi:
        raise ValueError("Minimal Judul atau Narasi harus diisi.")

    clean_label = _validate_label(label)
    clean_sumber = "Manual" if not sumber else str(sumber).strip()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO dataset_latih (judul, narasi, label, sumber)
            VALUES (?, ?, ?, ?)
            """,
            (clean_judul, clean_narasi, clean_label, clean_sumber),
        )
        return int(cursor.lastrowid)


def bulk_insert_dataset(
    df: pd.DataFrame,
    sumber: str = "Import",
    db_path: str | Path = DB_PATH,
) -> int:
    """Bulk insert a DataFrame into dataset_latih with case-insensitive column matching."""
    init_db(db_path)
    if df.empty:
        return 0

    cols = _resolve_case_insensitive_columns(df, ("judul", "narasi", "label"))
    clean_sumber = "Import" if not sumber else str(sumber).strip()

    labels_series = pd.to_numeric(df[cols["label"]], errors="coerce")
    invalid_mask = labels_series.isna() | (~labels_series.isin([0, 1]))
    if invalid_mask.any():
        bad_count = int(invalid_mask.sum())
        raise ValueError(
            f"Ditemukan {bad_count} baris dengan nilai kolom '{cols['label']}' "
            "yang bukan 0 atau 1."
        )

    judul_vals = df[cols["judul"]].fillna("").astype(str).tolist()
    narasi_vals = df[cols["narasi"]].fillna("").astype(str).tolist()
    label_vals = labels_series.astype(int).tolist()

    records = [
        (j.strip(), n.strip(), lbl, clean_sumber)
        for j, n, lbl in zip(judul_vals, narasi_vals, label_vals)
    ]

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO dataset_latih (judul, narasi, label, sumber)
            VALUES (?, ?, ?, ?)
            """,
            records,
        )
    return len(records)


def get_dataset_stats(db_path: str | Path = DB_PATH) -> dict[str, int]:
    """Return summary counts for dataset_latih and riwayat_prediksi."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        ds_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_latih,
                COALESCE(SUM(CASE WHEN label = 0 THEN 1 ELSE 0 END), 0) AS kelas_0,
                COALESCE(SUM(CASE WHEN label = 1 THEN 1 ELSE 0 END), 0) AS kelas_1
            FROM dataset_latih
            """
        ).fetchone()

        pred_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_prediksi,
                COALESCE(SUM(CASE WHEN prediksi_label = 0 THEN 1 ELSE 0 END), 0) AS prediksi_0,
                COALESCE(SUM(CASE WHEN prediksi_label = 1 THEN 1 ELSE 0 END), 0) AS prediksi_1
            FROM riwayat_prediksi
            """
        ).fetchone()

    return {
        "total_latih": int(ds_row["total_latih"]),
        "kelas_0": int(ds_row["kelas_0"]),
        "kelas_1": int(ds_row["kelas_1"]),
        "total_prediksi": int(pred_row["total_prediksi"]),
        "prediksi_0": int(pred_row["prediksi_0"]),
        "prediksi_1": int(pred_row["prediksi_1"]),
    }


def get_all_dataset(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Fetch all rows from dataset_latih ordered by ID ascending."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT id, judul, narasi, label, sumber, created_at
            FROM dataset_latih
            ORDER BY id ASC
            """,
            conn,
        )
    return df


def delete_dataset_row(row_id: int, db_path: str | Path = DB_PATH) -> bool:
    """Delete a single row from dataset_latih by ID. Return True if a row was deleted."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM dataset_latih WHERE id = ?", (int(row_id),))
        return cursor.rowcount > 0


def clear_dataset(db_path: str | Path = DB_PATH) -> int:
    """Delete all rows from dataset_latih and reset autoincrement counter."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM dataset_latih")
        deleted = int(cursor.rowcount)
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'dataset_latih'")
    return deleted


def insert_prediction(
    judul: str,
    narasi: str,
    prediksi_label: int,
    keterangan: str,
    decision_score: float,
    db_path: str | Path = DB_PATH,
) -> int:
    """Save a single classification result into riwayat_prediksi and return its ID."""
    init_db(db_path)
    clean_label = _validate_label(prediksi_label)
    clean_judul = "" if judul is None else str(judul).strip()
    clean_narasi = "" if narasi is None else str(narasi).strip()
    clean_ket = str(keterangan).strip()
    clean_score = float(decision_score)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO riwayat_prediksi (
                judul, narasi, prediksi_label, keterangan, decision_score
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_judul, clean_narasi, clean_label, clean_ket, clean_score),
        )
        return int(cursor.lastrowid)


def bulk_insert_predictions(
    df: pd.DataFrame,
    db_path: str | Path = DB_PATH,
) -> int:
    """Bulk insert batch prediction results into riwayat_prediksi."""
    init_db(db_path)
    if df.empty:
        return 0

    cols = _resolve_case_insensitive_columns(
        df, ("judul", "narasi", "prediksi_label", "keterangan", "decision_score")
    )

    judul_vals = df[cols["judul"]].fillna("").astype(str).tolist()
    narasi_vals = df[cols["narasi"]].fillna("").astype(str).tolist()
    label_vals = pd.to_numeric(df[cols["prediksi_label"]], errors="raise").astype(int).tolist()
    ket_vals = df[cols["keterangan"]].fillna("").astype(str).tolist()
    score_vals = pd.to_numeric(df[cols["decision_score"]], errors="raise").astype(float).tolist()

    records = [
        (j.strip(), n.strip(), _validate_label(lbl), k.strip(), float(sc))
        for j, n, lbl, k, sc in zip(judul_vals, narasi_vals, label_vals, ket_vals, score_vals)
    ]

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO riwayat_prediksi (
                judul, narasi, prediksi_label, keterangan, decision_score
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            records,
        )
    return len(records)


def get_prediction_history(
    label_filter: int | None = None,
    db_path: str | Path = DB_PATH,
) -> pd.DataFrame:
    """Fetch prediction history from riwayat_prediksi, optionally filtered by class 0 or 1."""
    init_db(db_path)
    query = """
        SELECT id, judul, narasi, prediksi_label, keterangan, decision_score, created_at
        FROM riwayat_prediksi
    """
    params: tuple[int, ...] = ()
    if label_filter is not None:
        valid_filter = _validate_label(label_filter)
        query += " WHERE prediksi_label = ?"
        params = (valid_filter,)

    query += " ORDER BY id DESC"

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def delete_prediction_row(row_id: int, db_path: str | Path = DB_PATH) -> bool:
    """Delete a single prediction history row by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM riwayat_prediksi WHERE id = ?", (int(row_id),))
        return cursor.rowcount > 0


def clear_prediction_history(db_path: str | Path = DB_PATH) -> int:
    """Delete all rows from riwayat_prediksi and reset autoincrement counter."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM riwayat_prediksi")
        deleted = int(cursor.rowcount)
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'riwayat_prediksi'")
    return deleted


def reset_all_tables(db_path: str | Path = DB_PATH) -> dict[str, int]:
    """Clear both dataset_latih and riwayat_prediksi tables."""
    deleted_dataset = clear_dataset(db_path)
    deleted_history = clear_prediction_history(db_path)
    return {
        "deleted_dataset": deleted_dataset,
        "deleted_history": deleted_history,
    }
