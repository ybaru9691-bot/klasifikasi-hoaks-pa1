"""Main Streamlit GUI application for SQLite-backed Hoax Classification (PA-I)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db
import ml_engine as ml
import report_generator as rg

LOCAL_TRAIN_CSV = Path("Data_latih.csv")
LOCAL_TEST_CSV = Path("Data_uji.csv")

MENU_DASHBOARD = "Dashboard"
MENU_INPUT = "Input & Import Data"
MENU_PROSES = "Proses & Prediksi (PA-I)"
MENU_LAPORAN = "Output Laporan"

st.set_page_config(
    page_title="Sistem Klasifikasi Berita Hoaks (PA-I)",
    page_icon="📰",
    layout="wide",
)


def _render_confusion_matrix_chart(cm_info: dict[str, Any]) -> None:
    """Render an interactive Plotly heatmap and table for the Confusion Matrix."""
    tn = int(cm_info.get("tn", 0))
    fp = int(cm_info.get("fp", 0))
    fn = int(cm_info.get("fn", 0))
    tp = int(cm_info.get("tp", 0))

    z = [[tn, fp], [fn, tp]]
    x_labels = ["Prediksi 0 (Non-Hoaks)", "Prediksi 1 (Hoaks)"]
    y_labels = ["Aktual 0 (Non-Hoaks)", "Aktual 1 (Hoaks)"]
    text_labels = [[f"TN: {tn}", f"FP: {fp}"], [f"FN: {fn}", f"TP: {tp}"]]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title="Confusion Matrix (Validasi 20%)",
        yaxis={"autorange": "reversed"},
        margin=dict(l=20, r=20, t=45, b=20),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_metrics_summary(metrics: dict[str, Any]) -> None:
    """Render model evaluation metrics, class report table, and confusion matrix."""
    dataset_info = metrics.get("dataset", {})
    train_info = metrics.get("training", {})
    eval_info = metrics.get("evaluation", {})
    cm_info = eval_info.get("confusion_matrix", {})
    c0 = eval_info.get("class_0", {})
    c1 = eval_info.get("class_1", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy Validasi", f"{eval_info.get('accuracy', 0) * 100:.2f}%")
    m2.metric("Macro F1-Score", f"{eval_info.get('macro_f1', 0) * 100:.2f}%")
    m3.metric("Epoch Konvergen (n_iter_)", f"{train_info.get('n_iter', '-')}")
    m4.metric("Jumlah Fitur TF-IDF", f"{dataset_info.get('num_tfidf_features', 0):,}")

    col_left, col_right = st.columns([1.15, 1.0], gap="large")
    with col_left:
        st.markdown("#### Metrik Evaluasi per Kelas")
        report_df = pd.DataFrame(
            [
                {
                    "Kelas": "0 - Valid / Non-Hoaks",
                    "Precision": f"{c0.get('precision', 0):.4f}",
                    "Recall": f"{c0.get('recall', 0):.4f}",
                    "F1-Score": f"{c0.get('f1_score', 0):.4f}",
                    "Support": int(c0.get("support", 0)),
                },
                {
                    "Kelas": "1 - Terindikasi Hoaks",
                    "Precision": f"{c1.get('precision', 0):.4f}",
                    "Recall": f"{c1.get('recall', 0):.4f}",
                    "F1-Score": f"{c1.get('f1_score', 0):.4f}",
                    "Support": int(c1.get("support", 0)),
                },
            ]
        )
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        st.markdown("#### Ringkasan Pembagian Data")
        st.write(
            f"- **Total Data Latih:** {dataset_info.get('total_rows', 0):,} baris\n"
            f"- **Split Latih (80%):** {dataset_info.get('train_rows', 0):,} baris "
            f"(`{dataset_info.get('train_class_distribution', {})}`)\n"
            f"- **Split Validasi (20%):** {dataset_info.get('val_rows', 0):,} baris "
            f"(`{dataset_info.get('val_class_distribution', {})}`)\n"
            f"- **Terakhir Dilatih:** `{metrics.get('trained_at', '-')}`"
        )

    with col_right:
        _render_confusion_matrix_chart(cm_info)


def render_dashboard_page() -> None:
    """Render Menu 1: Dashboard with DB stats, label distribution, and model metrics."""
    st.header(" Dashboard Sistem Klasifikasi Berita Hoaks")
    st.caption(
        "Ringkasan dataset SQLite (`hoaks_system.db`), distribusi label, dan performa model Passive-Aggressive PA-I."
    )

    stats = db.get_dataset_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data Latih di DB", f"{stats['total_latih']:,}")
    c2.metric("Kelas 0 (Valid / Non-Hoaks)", f"{stats['kelas_0']:,}")
    c3.metric("Kelas 1 (Terindikasi Hoaks)", f"{stats['kelas_1']:,}")
    c4.metric("Total Prediksi Tersimpan", f"{stats['total_prediksi']:,}")

    st.divider()

    col_chart, col_pred_stat = st.columns([1.3, 1.0], gap="large")
    with col_chart:
        st.subheader("Distribusi Label Dataset Latih")
        if stats["total_latih"] == 0:
            st.info(
                "Belum ada data latih di database. Buka menu **Input & Import Data** untuk mengimpor atau menambahkan data."
            )
        else:
            dist_df = pd.DataFrame(
                {
                    "Kategori": [
                        "0 - Valid / Non-Hoaks",
                        "1 - Terindikasi Hoaks",
                    ],
                    "Jumlah": [stats["kelas_0"], stats["kelas_1"]],
                }
            )
            fig = px.bar(
                dist_df,
                x="Kategori",
                y="Jumlah",
                color="Kategori",
                text="Jumlah",
                color_discrete_map={
                    "0 - Valid / Non-Hoaks": "#16a34a",
                    "1 - Terindikasi Hoaks": "#dc2626",
                },
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                showlegend=False,
                margin=dict(l=20, r=20, t=20, b=20),
                height=320,
                yaxis_title="Jumlah Berita",
                xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_pred_stat:
        st.subheader("Rekapan Riwayat Prediksi")
        if stats["total_prediksi"] == 0:
            st.info(
                "Belum ada riwayat prediksi tersimpan. Lakukan klasifikasi pada menu **Proses & Prediksi (PA-I)**."
            )
        else:
            pred_df = pd.DataFrame(
                {
                    "Hasil": [
                        "0 - Valid / Non-Hoaks",
                        "1 - Terindikasi Hoaks",
                    ],
                    "Jumlah": [stats["prediksi_0"], stats["prediksi_1"]],
                }
            )
            fig_pie = px.pie(
                pred_df,
                names="Hasil",
                values="Jumlah",
                hole=0.45,
                color="Hasil",
                color_discrete_map={
                    "0 - Valid / Non-Hoaks": "#16a34a",
                    "1 - Terindikasi Hoaks": "#dc2626",
                },
            )
            fig_pie.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=320)
            st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()
    st.subheader("Performa Model Terlatih (`models/metrics.json`)")
    metrics = ml.load_metrics()
    if metrics is None:
        st.warning(
            "Model belum dilatih atau `models/metrics.json` belum tersedia. "
            "Silakan latih model melalui menu **Proses & Prediksi (PA-I)**."
        )
    else:
        _render_metrics_summary(metrics)


def render_input_import_page() -> None:
    """Render Menu 2: Import CSV/Excel, local Data_latih.csv auto-import, and manual input."""
    st.header(" Input & Import Data Latih")
    st.caption(
        "Kelola dataset latih di SQLite (`dataset_latih`) melalui unggah file Excel/CSV, impor otomatis lokal, atau input manual."
    )

    tab_import, tab_manual = st.tabs(
        [" Import Excel / CSV", " Form Input Manual"]
    )

    with tab_import:
        st.subheader("Impor Dataset dari File Excel / CSV")
        st.markdown(
            "File harus memiliki kolom `judul`, `narasi`, dan `label` (bernilai `0` atau `1`, *case-insensitive*) "
            "dengan jumlah minimal **100 baris data**."
        )

        # Quick auto-import button for Data_latih.csv
        has_local_train = LOCAL_TRAIN_CSV.exists()
        col_auto1, col_auto2 = st.columns([1.4, 2.0])
        with col_auto1:
            if st.button(
                " Impor Otomatis Data_latih.csv dari Folder Lokal",
                type="secondary",
                disabled=not has_local_train,
                use_container_width=True,
            ):
                try:
                    local_df = ml.read_tabular_file(LOCAL_TRAIN_CSV)
                    inserted = db.bulk_insert_dataset(local_df, sumber="Data_latih.csv")
                    st.success(
                        f"Berhasil mengimpor **{inserted:,}** baris dari `Data_latih.csv` ke database SQLite!"
                    )
                except Exception as exc:
                    st.error(f"Gagal mengimpor `Data_latih.csv`: {exc}")
        with col_auto2:
            if has_local_train:
                st.caption("`Data_latih.csv` ditemukan di folder root workspace dan siap diimpor.")
            else:
                st.caption(
                    "`Data_latih.csv` tidak ditemukan di folder root workspace. Anda tetap dapat mengunggah file di bawah."
                )

        st.divider()
        uploaded_file = st.file_uploader(
            "Unggah File Dataset (.csv atau .xlsx)",
            type=["csv", "xlsx"],
            key="upload_dataset_file",
        )

        if uploaded_file is not None:
            try:
                upload_df = ml.read_tabular_file(uploaded_file, filename=uploaded_file.name)
                cols = ml.resolve_columns(upload_df, required=("judul", "narasi", "label"))

                st.write(
                    f"File **{uploaded_file.name}** terbaca: **{len(upload_df):,}** baris data."
                )
                st.dataframe(upload_df.head(10), use_container_width=True, hide_index=True)

                if len(upload_df) < 100:
                    st.warning(
                        f"Jumlah data pada file ({len(upload_df)} baris) kurang dari batas minimal **100 baris data**. "
                        "Gunakan file dengan minimal 100 data atau tambahkan data secara bertahap."
                    )
                else:
                    label_series = pd.to_numeric(upload_df[cols["label"]], errors="coerce")
                    c0_count = int((label_series == 0).sum())
                    c1_count = int((label_series == 1).sum())
                    st.info(
                        f"Distribusi label terdeteksi: Kelas 0 = **{c0_count:,}** | Kelas 1 = **{c1_count:,}**"
                    )
                    if st.button(
                        " Simpan Dataset Unggahan ke Database",
                        type="primary",
                    ):
                        inserted = db.bulk_insert_dataset(
                            upload_df, sumber=f"Upload: {uploaded_file.name}"
                        )
                        st.success(
                            f"Berhasil menyimpan **{inserted:,}** baris data ke tabel `dataset_latih`!"
                        )
            except Exception as exc:
                st.error(f"File tidak valid atau gagal diproses: {exc}")

    with tab_manual:
        st.subheader("Tambah Data Latih Secara Manual")
        with st.form("manual_dataset_form", clear_on_submit=True):
            judul_input = st.text_input(
                "Judul Berita",
                placeholder="Masukkan judul berita...",
            )
            narasi_input = st.text_area(
                "Narasi Berita",
                height=180,
                placeholder="Masukkan isi atau narasi lengkap berita...",
            )
            label_choice = st.radio(
                "Label Kelas",
                options=[0, 1],
                format_func=lambda x: (
                    "0 - Valid / Non-Hoaks" if x == 0 else "1 - Terindikasi Hoaks"
                ),
                horizontal=True,
            )
            submitted = st.form_submit_button("Simpan Data ke Database", type="primary")

            if submitted:
                try:
                    new_id = db.insert_dataset_row(
                        judul=judul_input,
                        narasi=narasi_input,
                        label=label_choice,
                        sumber="Manual",
                    )
                    st.success(f"Data latih baru berhasil disimpan dengan ID #{new_id}.")
                except Exception as exc:
                    st.error(f"Gagal menyimpan data: {exc}")

    st.divider()
    st.subheader("Pratinjau Data Latih di Database (`dataset_latih`)")
    df_db = db.get_all_dataset()

    if df_db.empty:
        st.info("Tabel `dataset_latih` masih kosong.")
        return

    st.write(f"Total baris tersimpan: **{len(df_db):,}**")
    preview_limit = st.slider(
        "Jumlah baris terbaru yang ditampilkan",
        min_value=10,
        max_value=min(500, max(10, len(df_db))),
        value=min(50, len(df_db)),
        step=10,
    )
    st.dataframe(
        df_db.sort_values(by="id", ascending=False).head(preview_limit),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("🗑️ Kelola / Hapus Data Latih"):
        col_del1, col_del2 = st.columns(2, gap="large")
        with col_del1:
            del_id = st.number_input(
                "Hapus 1 Baris berdasarkan ID",
                min_value=1,
                step=1,
                value=int(df_db["id"].iloc[-1]),
            )
            if st.button("Hapus Baris Terpilih"):
                if db.delete_dataset_row(int(del_id)):
                    st.success(f"Baris ID #{int(del_id)} berhasil dihapus.")
                    st.rerun()
                else:
                    st.warning(f"ID #{int(del_id)} tidak ditemukan.")

        with col_del2:
            confirm_clear = st.checkbox(
                "Saya yakin ingin mengosongkan seluruh tabel `dataset_latih`"
            )
            if st.button(
                "Kosongkan Semua Data Latih",
                type="secondary",
                disabled=not confirm_clear,
            ):
                deleted_count = db.clear_dataset()
                st.success(f"Berhasil menghapus {deleted_count:,} baris dari `dataset_latih`.")
                st.rerun()


def _load_random_test_sample() -> None:
    """Populate single-prediction inputs from local Data_uji.csv."""
    if not LOCAL_TEST_CSV.exists():
        return
    df = ml.read_tabular_file(LOCAL_TEST_CSV)
    cols = ml.resolve_columns(df, required=("judul", "narasi"))
    if df.empty:
        return
    sample_row = df.sample(n=1).iloc[0]
    st.session_state["single_judul"] = (
        "" if pd.isna(sample_row[cols["judul"]]) else str(sample_row[cols["judul"]])
    )
    st.session_state["single_narasi"] = (
        "" if pd.isna(sample_row[cols["narasi"]]) else str(sample_row[cols["narasi"]])
    )


def _reset_single_inputs() -> None:
    """Clear single-prediction inputs."""
    st.session_state["single_judul"] = ""
    st.session_state["single_narasi"] = ""


def render_proses_prediksi_page() -> None:
    """Render Menu 3: Model training from SQLite + single and batch PA-I prediction."""
    st.header(" Proses & Prediksi (Passive-Aggressive PA-I)")
    st.caption(
        "Latih model langsung dari data SQLite dan lakukan uji klasifikasi berita satuan maupun batch."
    )

    # Section 1: Model Training
    st.subheader("1. Pelatihan Model dari Database")
    stats = db.get_dataset_stats()
    info_c1, info_c2, info_c3 = st.columns(3)
    info_c1.metric("Data Latih Tersedia", f"{stats['total_latih']:,}")
    info_c2.metric("Kelas 0 (Non-Hoaks)", f"{stats['kelas_0']:,}")
    info_c3.metric("Kelas 1 (Hoaks)", f"{stats['kelas_1']:,}")

    train_clicked = st.button(
        " Latih Model PA-I dari Database",
        type="primary",
        disabled=stats["total_latih"] < 10,
    )
    if stats["total_latih"] < 10:
        st.caption("Minimal 10 baris data latih dengan kedua kelas (0 dan 1) diperlukan untuk melatih model.")

    if train_clicked:
        with st.spinner("Sedang mengekstraksi fitur TF-IDF dan melatih model PA-I..."):
            try:
                df_train = db.get_all_dataset()
                new_metrics = ml.train_from_dataframe(df_train)
                st.session_state["latest_trained_metrics"] = new_metrics
                st.success(
                    f"Pelatihan selesai! Validation Accuracy: "
                    f"**{new_metrics['evaluation']['accuracy'] * 100:.2f}%** | "
                    f"Macro F1: **{new_metrics['evaluation']['macro_f1'] * 100:.2f}%**"
                )
            except Exception as exc:
                st.error(f"Gagal melatih model: {exc}")

    if "latest_trained_metrics" in st.session_state:
        with st.expander("Lihat Hasil Evaluasi Pelatihan Terbaru", expanded=True):
            _render_metrics_summary(st.session_state["latest_trained_metrics"])

    st.divider()

    # Section 2: Classification Testing
    st.subheader("2. Uji Klasifikasi Berita")
    if not ml.model_artifacts_exist():
        st.warning(
            "Model terlatih belum ditemukan (`models/pa1_model.joblib`). "
            "Klik tombol **Latih Model PA-I dari Database** di atas terlebih dahulu."
        )
        return

    tab_single, tab_batch = st.tabs(["🔍 Prediksi Satuan", "📑 Prediksi Batch"])

    with tab_single:
        if "single_judul" not in st.session_state:
            st.session_state["single_judul"] = ""
        if "single_narasi" not in st.session_state:
            st.session_state["single_narasi"] = ""

        col_in, col_out = st.columns([1.1, 1.0], gap="large")
        with col_in:
            st.text_input(
                "Judul Berita",
                key="single_judul",
                placeholder="Masukkan judul berita yang ingin diuji...",
            )
            st.text_area(
                "Narasi Berita",
                key="single_narasi",
                height=240,
                placeholder="Masukkan isi atau narasi lengkap berita...",
            )

            has_test_csv = LOCAL_TEST_CSV.exists()
            b1, b2, b3 = st.columns([1.3, 1.4, 0.8])
            with b1:
                predict_btn = st.button(
                    "Prediksi & Simpan",
                    type="primary",
                    use_container_width=True,
                )
            with b2:
                st.button(
                    "Muat Contoh Data_uji.csv",
                    on_click=_load_random_test_sample,
                    disabled=not has_test_csv,
                    use_container_width=True,
                )
            with b3:
                st.button(
                    "Reset",
                    on_click=_reset_single_inputs,
                    use_container_width=True,
                )

        with col_out:
            st.markdown("#### Hasil Klasifikasi & Simpan Otomatis")
            if predict_btn:
                try:
                    res = ml.predict_single(
                        st.session_state["single_judul"],
                        st.session_state["single_narasi"],
                    )
                    saved_id = db.insert_prediction(
                        judul=res["judul"],
                        narasi=res["narasi"],
                        prediksi_label=res["prediksi_label"],
                        keterangan=res["keterangan"],
                        decision_score=res["decision_score"],
                    )

                    if res["prediksi_label"] == 1:
                        st.error(f"### 1 - {res['keterangan']}")
                    else:
                        st.success(f"### 0 - {res['keterangan']}")

                    mc1, mc2 = st.columns(2)
                    mc1.metric("Kelas Prediksi", str(res["prediksi_label"]))
                    mc2.metric(
                        "Skor Keputusan f(x) = w·x + b",
                        f"{res['decision_score']:+.4f}",
                        delta="≥ 0 → Hoaks (1)" if res["decision_score"] >= 0 else "< 0 → Non-Hoaks (0)",
                        delta_color="off",
                    )
                    st.caption(
                        f"Bias model `b` = `{res['intercept']:+.4f}` | "
                        f"Tersimpan otomatis ke `riwayat_prediksi` (ID #{saved_id})."
                    )

                    st.markdown("##### Fitur TF-IDF Paling Berpengaruh")
                    if res["top_features"]:
                        st.dataframe(
                            pd.DataFrame(res["top_features"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("Tidak ada kata atau bigram yang cocok dengan kosakata TF-IDF model.")
                except Exception as exc:
                    st.error(f"Gagal memprediksi: {exc}")
            else:
                st.info(
                    "Isi Judul dan Narasi di kolom kiri lalu tekan **Prediksi & Simpan** "
                    "untuk melihat hasil klasifikasi beserta fitur TF-IDF dominan."
                )

    with tab_batch:
        st.markdown(
            "Unggah file uji (`.csv` atau `.xlsx` berisi kolom `judul` dan `narasi`) "
            "atau muat langsung `Data_uji.csv` dari folder lokal untuk memprediksi seluruh baris "
            "dan menyimpannya ke tabel `riwayat_prediksi`."
        )

        col_b1, col_b2 = st.columns([1.4, 2.0])
        has_local_test = LOCAL_TEST_CSV.exists()
        with col_b1:
            local_batch_clicked = st.button(
                "⚡ Muat & Prediksi Data_uji.csv Lokal",
                disabled=not has_local_test,
                use_container_width=True,
            )
        with col_b2:
            if not has_local_test:
                st.caption("`Data_uji.csv` tidak ditemukan di root folder. Gunakan unggah file di bawah.")
            else:
                st.caption("`Data_uji.csv` ditemukan di root folder dan siap diprediksi.")

        if local_batch_clicked:
            with st.spinner("Memproses prediksi batch Data_uji.csv..."):
                try:
                    df_local = ml.read_tabular_file(LOCAL_TEST_CSV)
                    batch_res = ml.predict_batch_df(df_local)
                    saved_count = db.bulk_insert_predictions(batch_res)
                    st.session_state["last_batch_result"] = batch_res
                    st.success(
                        f"Berhasil memprediksi dan menyimpan **{saved_count:,}** baris ke `riwayat_prediksi`!"
                    )
                except Exception as exc:
                    st.error(f"Gagal memproses Data_uji.csv: {exc}")

        st.divider()
        batch_file = st.file_uploader(
            "Unggah File Uji (.csv atau .xlsx)",
            type=["csv", "xlsx"],
            key="upload_batch_test_file",
        )
        if batch_file is not None:
            if st.button("🚀 Jalankan Prediksi Batch & Simpan ke Database", type="primary"):
                with st.spinner("Memproses prediksi batch..."):
                    try:
                        df_up = ml.read_tabular_file(batch_file, filename=batch_file.name)
                        batch_res = ml.predict_batch_df(df_up)
                        saved_count = db.bulk_insert_predictions(batch_res)
                        st.session_state["last_batch_result"] = batch_res
                        st.success(
                            f"Berhasil memprediksi dan menyimpan **{saved_count:,}** baris dari `{batch_file.name}` ke `riwayat_prediksi`!"
                        )
                    except Exception as exc:
                        st.error(f"Gagal memproses file batch: {exc}")

        if "last_batch_result" in st.session_state:
            res_df: pd.DataFrame = st.session_state["last_batch_result"]
            st.markdown("#### Hasil Prediksi Batch Terakhir")
            s1, s2, s3 = st.columns(3)
            s1.metric("Total Diprediksi", f"{len(res_df):,}")
            s2.metric("Valid / Non-Hoaks (0)", f"{int((res_df['prediksi_label'] == 0).sum()):,}")
            s3.metric("Terindikasi Hoaks (1)", f"{int((res_df['prediksi_label'] == 1).sum()):,}")
            st.dataframe(res_df.head(100), use_container_width=True, hide_index=True)


def render_output_laporan_page() -> None:
    """Render Menu 4: Prediction history filterable table and Excel/PDF export."""
    st.header("📄 Output Laporan & Riwayat Prediksi")
    st.caption(
        "Tinjau seluruh riwayat klasifikasi dari database SQLite, filter berdasarkan kelas prediksi, dan unduh laporan resmi."
    )

    filter_option = st.selectbox(
        "Filter Kelas Prediksi",
        options=["Semua", "0 - Valid / Non-Hoaks", "1 - Terindikasi Hoaks"],
    )
    label_filter = None
    if filter_option.startswith("0"):
        label_filter = 0
    elif filter_option.startswith("1"):
        label_filter = 1

    history_df = db.get_prediction_history(label_filter=label_filter)
    metrics = ml.load_metrics()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Data Ditampilkan", f"{len(history_df):,}")
    c2.metric(
        "Valid / Non-Hoaks (0)",
        f"{int((history_df['prediksi_label'] == 0).sum()) if not history_df.empty else 0:,}",
    )
    c3.metric(
        "Terindikasi Hoaks (1)",
        f"{int((history_df['prediksi_label'] == 1).sum()) if not history_df.empty else 0:,}",
    )

    if history_df.empty:
        st.info(
            "Belum ada data riwayat prediksi yang sesuai filter. Jalankan prediksi pada menu **Proses & Prediksi (PA-I)**."
        )
        return

    st.subheader("Ekspor Laporan")
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_bytes = rg.export_to_excel(history_df)
    pdf_bytes = rg.export_to_pdf(history_df, metrics)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="📥 Download Laporan Excel (.xlsx)",
            data=excel_bytes,
            file_name=f"laporan_hoaks_{timestamp_str}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="📑 Download Laporan PDF (.pdf)",
            data=pdf_bytes,
            file_name=f"laporan_hoaks_{timestamp_str}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Tabel Riwayat Prediksi (`riwayat_prediksi`)")
    st.dataframe(history_df, use_container_width=True, hide_index=True)

    with st.expander("🗑️ Kelola / Hapus Riwayat Prediksi"):
        d1, d2 = st.columns(2, gap="large")
        with d1:
            del_pred_id = st.number_input(
                "Hapus 1 Riwayat berdasarkan ID",
                min_value=1,
                step=1,
                value=int(history_df["id"].iloc[0]),
            )
            if st.button("Hapus Riwayat Terpilih"):
                if db.delete_prediction_row(int(del_pred_id)):
                    st.success(f"Riwayat ID #{int(del_pred_id)} berhasil dihapus.")
                    st.rerun()
                else:
                    st.warning(f"ID #{int(del_pred_id)} tidak ditemukan.")

        with d2:
            confirm_clear_hist = st.checkbox(
                "Saya yakin ingin mengosongkan seluruh tabel `riwayat_prediksi`"
            )
            if st.button(
                "Kosongkan Semua Riwayat Prediksi",
                disabled=not confirm_clear_hist,
            ):
                deleted_hist = db.clear_prediction_history()
                st.success(f"Berhasil menghapus {deleted_hist:,} baris riwayat prediksi.")
                st.rerun()


def main() -> None:
    db.init_db()

    with st.sidebar:
        st.title("📰 Hoax Detector PA-I")
        st.caption("Klasifikasi Berita Hoaks Berbasis SQLite")

        selected_menu = st.radio(
            "Navigasi Menu",
            options=[MENU_DASHBOARD, MENU_INPUT, MENU_PROSES, MENU_LAPORAN],
        )

        st.divider()
        stats = db.get_dataset_stats()
        model_ready = ml.model_artifacts_exist()
        st.markdown("**Status Sistem**")
        st.write(f"- **Database:** `hoaks_system.db`")
        st.write(f"- **Data Latih:** `{stats['total_latih']:,}` baris")
        st.write(f"- **Riwayat Prediksi:** `{stats['total_prediksi']:,}` baris")
        st.write(
            f"- **Model PA-I:** {'✅ Siap' if model_ready else '⚠️ Belum Dilatih'}"
        )

    if selected_menu == MENU_DASHBOARD:
        render_dashboard_page()
    elif selected_menu == MENU_INPUT:
        render_input_import_page()
    elif selected_menu == MENU_PROSES:
        render_proses_prediksi_page()
    elif selected_menu == MENU_LAPORAN:
        render_output_laporan_page()


if __name__ == "__main__":
    main()
