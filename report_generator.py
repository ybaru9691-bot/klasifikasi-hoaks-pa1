"""Report generator module for exporting hoax classification results to Excel and PDF."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
from fpdf import FPDF
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

REPORT_TITLE = "Laporan Hasil Klasifikasi Berita Hoaks (Passive-Aggressive PA-I)"


def _prepare_export_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize prediction history DataFrame columns for export."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "id",
                "judul",
                "narasi",
                "prediksi_label",
                "keterangan",
                "decision_score",
                "created_at",
            ]
        )

    out = df.copy()
    defaults = {
        "id": range(1, len(out) + 1),
        "judul": "",
        "narasi": "",
        "prediksi_label": 0,
        "keterangan": "",
        "decision_score": 0.0,
        "created_at": "-",
    }
    for col, default_val in defaults.items():
        if col not in out.columns:
            out[col] = default_val

    out["judul"] = out["judul"].fillna("").astype(str)
    out["narasi"] = out["narasi"].fillna("").astype(str)
    out["prediksi_label"] = pd.to_numeric(out["prediksi_label"], errors="coerce").fillna(0).astype(int)
    out["keterangan"] = out["keterangan"].fillna("").astype(str)
    out["decision_score"] = pd.to_numeric(out["decision_score"], errors="coerce").fillna(0.0).astype(float)
    out["created_at"] = out["created_at"].fillna("-").astype(str)
    return out


def _summarize_predictions(df: pd.DataFrame) -> tuple[int, int, int]:
    """Return (total, valid_count, hoax_count) from normalized DataFrame."""
    total = int(len(df))
    if total == 0:
        return 0, 0, 0
    hoax = int((df["prediksi_label"] == 1).sum())
    valid = int((df["prediksi_label"] == 0).sum())
    return total, valid, hoax


def export_to_excel(df: pd.DataFrame) -> bytes:
    """Generate a formatted Excel (.xlsx) report as bytes using openpyxl."""
    clean_df = _prepare_export_df(df)
    total, valid_count, hoax_count = _summarize_predictions(clean_df)

    wb = Workbook()
    ws = wb.active
    ws.title = "Laporan Prediksi"

    thin_side = Side(style="thin", color="CBD5E1")
    border_all = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    title_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    summary_fill = PatternFill(start_color="EFF6FF", end_color="EFF6FF", fill_type="solid")
    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    hoax_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    valid_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")

    # Title Banner
    ws.merge_cells("A1:G1")
    ws["A1"] = REPORT_TITLE
    ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    ws["A1"].fill = title_fill
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    ws.merge_cells("A2:G2")
    ws["A2"] = f"Dicetak pada: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="334155")
    ws["A2"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 20

    # Summary Block
    summary_rows = [
        ("Total Data Prediksi", total),
        ("Kelas 0 - Valid / Non-Hoaks", valid_count),
        ("Kelas 1 - Terindikasi Hoaks", hoax_count),
    ]
    for idx, (label_text, val) in enumerate(summary_rows, start=4):
        ws.cell(row=idx, column=1, value=label_text).font = Font(name="Calibri", size=11, bold=True)
        ws.cell(row=idx, column=1).fill = summary_fill
        ws.cell(row=idx, column=1).border = border_all

        val_cell = ws.cell(row=idx, column=2, value=val)
        val_cell.font = Font(name="Calibri", size=11, bold=True, color="1E3A8A")
        val_cell.fill = summary_fill
        val_cell.alignment = Alignment(horizontal="center", vertical="center")
        val_cell.border = border_all
        ws.merge_cells(start_row=idx, start_column=1, end_row=idx, end_column=1)

    # Table Headers
    header_row_idx = 8
    headers = [
        "No",
        "Judul Berita",
        "Narasi Berita",
        "Prediksi Label",
        "Keterangan",
        "Decision Score",
        "Waktu Prediksi",
    ]
    for col_idx, header_text in enumerate(headers, start=1):
        cell = ws.cell(row=header_row_idx, column=col_idx, value=header_text)
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_all
    ws.row_dimensions[header_row_idx].height = 24

    # Table Data
    for row_num, (_, row) in enumerate(clean_df.iterrows(), start=1):
        excel_row = header_row_idx + row_num
        row_values = [
            row_num,
            row["judul"],
            row["narasi"],
            int(row["prediksi_label"]),
            row["keterangan"],
            round(float(row["decision_score"]), 6),
            row["created_at"],
        ]

        for col_idx, value in enumerate(row_values, start=1):
            cell = ws.cell(row=excel_row, column=col_idx, value=value)
            cell.font = Font(name="Calibri", size=10, color="0F172A")
            cell.border = border_all

            if col_idx in (1, 4, 7):
                cell.alignment = Alignment(horizontal="center", vertical="top")
            elif col_idx == 6:
                cell.alignment = Alignment(horizontal="right", vertical="top")
                cell.number_format = "0.0000"
            elif col_idx == 5:
                cell.alignment = Alignment(horizontal="center", vertical="top")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

            if col_idx in (4, 5):
                cell.fill = hoax_fill if int(row["prediksi_label"]) == 1 else valid_fill
                cell.font = Font(
                    name="Calibri",
                    size=10,
                    bold=True,
                    color="991B1B" if int(row["prediksi_label"]) == 1 else "166534",
                )
            elif row_num % 2 == 0:
                cell.fill = zebra_fill

    column_widths = {1: 8, 2: 38, 3: 56, 4: 15, 5: 22, 6: 16, 7: 22}
    for col_idx, width in column_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.freeze_panes = f"A{header_row_idx + 1}"

    buffer = BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def _sanitize_pdf_text(text: Any) -> str:
    """Convert arbitrary Unicode text safely into Latin-1 compatible text for built-in PDF fonts."""
    if text is None:
        return ""
    s = str(text)
    replacements = {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2014": "-",
        "\u2013": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\r": " ",
        "\n": " ",
        "\t": " ",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _wrap_text_to_lines(pdf: FPDF, text: str, max_width: float, max_lines: int = 4) -> list[str]:
    """Wrap text into lines that fit within max_width in the current PDF font."""
    clean = " ".join(_sanitize_pdf_text(text).split())
    if not clean:
        return ["-"]

    words = clean.split(" ")
    lines: list[str] = []
    current = ""

    for word in words:
        candidate = word if not current else f"{current} {word}"
        if pdf.get_string_width(candidate) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
                current = word
            else:
                # Word itself is longer than cell width; split character by character
                chunk = ""
                for ch in word:
                    if pdf.get_string_width(chunk + ch) <= max_width:
                        chunk += ch
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = ch
                current = chunk

        if len(lines) >= max_lines:
            break

    if current and len(lines) < max_lines:
        lines.append(current)
    elif len(lines) == max_lines and words:
        last = lines[-1]
        if len(last) > 3:
            while pdf.get_string_width(last + "...") > max_width and len(last) > 1:
                last = last[:-1]
            lines[-1] = last + "..."

    return lines or ["-"]


class _HoaxReportPDF(FPDF):
    """Custom FPDF document with automatic header and footer."""

    def header(self) -> None:
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(30, 58, 138)
        self.cell(0, 8, _sanitize_pdf_text(REPORT_TITLE), ln=True, align="C")
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            5,
            f"Dicetak pada: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ln=True,
            align="C",
        )
        self.set_draw_color(203, 213, 225)
        self.line(10, self.get_y() + 2, self.w - 10, self.get_y() + 2)
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Halaman {self.page_no()}", align="C")


def export_to_pdf(df: pd.DataFrame, metrics: dict[str, Any] | None = None) -> bytes:
    """Generate a formal PDF report containing model metrics and prediction history."""
    clean_df = _prepare_export_df(df)
    total, valid_count, hoax_count = _summarize_predictions(clean_df)

    pdf = _HoaxReportPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Section 1: Summary of Predictions
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "1. Ringkasan Hasil Prediksi", ln=True)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        0,
        6,
        (
            f"Total Data Prediksi: {total} berita   |   "
            f"Valid / Non-Hoaks (0): {valid_count}   |   "
            f"Terindikasi Hoaks (1): {hoax_count}"
        ),
        ln=True,
    )
    pdf.ln(2)

    # Section 2: Model Metrics Summary
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "2. Ringkasan Metrik Evaluasi Model (Passive-Aggressive PA-I)", ln=True)

    if metrics:
        eval_info = metrics.get("evaluation", {})
        ds_info = metrics.get("dataset", {})
        tr_info = metrics.get("training", {})
        cm_info = eval_info.get("confusion_matrix", {})
        c0 = eval_info.get("class_0", {})
        c1 = eval_info.get("class_1", {})

        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(
            0,
            5.5,
            (
                f"Accuracy: {eval_info.get('accuracy', 0) * 100:.2f}%   |   "
                f"Macro F1: {eval_info.get('macro_f1', 0) * 100:.2f}%   |   "
                f"Epoch (n_iter_): {tr_info.get('n_iter', '-')}   |   "
                f"Total Data Latih: {ds_info.get('total_rows', 0)}   |   "
                f"Fitur TF-IDF: {ds_info.get('num_tfidf_features', 0)}"
            ),
            ln=True,
        )
        pdf.cell(
            0,
            5.5,
            (
                f"Kelas 0 (Non-Hoaks) -> Precision: {c0.get('precision', 0):.4f}, "
                f"Recall: {c0.get('recall', 0):.4f}, F1: {c0.get('f1_score', 0):.4f}   |   "
                f"Kelas 1 (Hoaks) -> Precision: {c1.get('precision', 0):.4f}, "
                f"Recall: {c1.get('recall', 0):.4f}, F1: {c1.get('f1_score', 0):.4f}"
            ),
            ln=True,
        )
        pdf.cell(
            0,
            5.5,
            (
                f"Confusion Matrix -> TN: {cm_info.get('tn', 0)}, "
                f"FP: {cm_info.get('fp', 0)}, "
                f"FN: {cm_info.get('fn', 0)}, "
                f"TP: {cm_info.get('tp', 0)}"
            ),
            ln=True,
        )
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(
            0,
            5.5,
            "Metrik evaluasi model belum tersedia (models/metrics.json belum dibuat).",
            ln=True,
        )

    pdf.ln(3)

    # Section 3: Prediction History Table
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "3. Tabel Riwayat Hasil Prediksi", ln=True)

    # Landscape A4 width = 297mm, margins 10mm each -> 277mm usable width
    col_specs = [
        ("No", 12, "C"),
        ("Judul Berita", 92, "L"),
        ("Narasi Ringkas", 82, "L"),
        ("Label", 14, "C"),
        ("Keterangan", 34, "C"),
        ("Skor", 18, "R"),
        ("Waktu", 25, "C"),
    ]

    def draw_table_header() -> None:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(15, 23, 42)
        pdf.set_text_color(255, 255, 255)
        pdf.set_draw_color(15, 23, 42)
        for title, width, align in col_specs:
            pdf.cell(width, 7, title, border=1, align=align, fill=True)
        pdf.ln()

    if clean_df.empty:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 8, "Belum ada riwayat prediksi tersimpan di database.", ln=True)
        return bytes(pdf.output())

    draw_table_header()

    line_height = 4.6
    pdf.set_draw_color(203, 213, 225)

    for idx_num, (_, row) in enumerate(clean_df.iterrows(), start=1):
        pdf.set_font("Helvetica", "", 8)
        judul_lines = _wrap_text_to_lines(pdf, row["judul"], col_specs[1][1] - 3, max_lines=3)
        narasi_lines = _wrap_text_to_lines(pdf, row["narasi"], col_specs[2][1] - 3, max_lines=3)

        num_lines = max(len(judul_lines), len(narasi_lines), 1)
        row_height = max(num_lines * line_height + 2.0, 7.0)

        if pdf.get_y() + row_height > pdf.page_break_trigger:
            pdf.add_page()
            draw_table_header()

        x_start = pdf.get_x()
        y_start = pdf.get_y()

        is_even = idx_num % 2 == 0
        bg_rgb = (248, 250, 252) if is_even else (255, 255, 255)
        pdf.set_fill_color(*bg_rgb)
        pdf.set_text_color(15, 23, 42)

        # Draw cell boxes and content
        x_curr = x_start
        cell_values = [
            str(idx_num),
            "\n".join(judul_lines),
            "\n".join(narasi_lines),
            str(int(row["prediksi_label"])),
            _sanitize_pdf_text(row["keterangan"]),
            f"{float(row['decision_score']):+.4f}",
            _sanitize_pdf_text(row["created_at"])[:16],
        ]

        for col_i, ((_, width, align), val_text) in enumerate(zip(col_specs, cell_values)):
            # Highlight label & keterangan cells
            if col_i in (3, 4):
                if int(row["prediksi_label"]) == 1:
                    pdf.set_fill_color(254, 226, 226)
                    pdf.set_text_color(153, 27, 27)
                else:
                    pdf.set_fill_color(220, 252, 231)
                    pdf.set_text_color(22, 101, 52)
                pdf.set_font("Helvetica", "B", 8)
            else:
                pdf.set_fill_color(*bg_rgb)
                pdf.set_text_color(15, 23, 42)
                pdf.set_font("Helvetica", "", 8)

            pdf.rect(x_curr, y_start, width, row_height, style="DF")

            if col_i in (1, 2):
                pdf.set_xy(x_curr + 1.2, y_start + 1.0)
                pdf.multi_cell(width - 2.4, line_height, val_text, border=0, align=align)
            else:
                pdf.set_xy(x_curr + 1.0, y_start)
                pdf.cell(width - 2.0, row_height, val_text, border=0, align=align)

            x_curr += width

        pdf.set_xy(x_start, y_start + row_height)

    return bytes(pdf.output())
