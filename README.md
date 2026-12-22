# Sistem Aplikasi Klasifikasi Berita Hoaks (Passive-Aggressive PA-I + SQLite)

Aplikasi GUI berbasis **Streamlit** dan database **SQLite** untuk mengelola dataset berita, melatih model klasifikasi hoaks berbahasa Indonesia menggunakan **TF-IDF + Passive-Aggressive I (PA-I)**, melakukan prediksi satuan maupun batch, serta mengekspor laporan resmi ke format **Excel (.xlsx)** dan **PDF (.pdf)**.

---

## Struktur Proyek

```text
.
├── app.py                  # Aplikasi utama GUI Streamlit (4 menu navigasi sidebar)
├── database.py             # Modul manajemen database SQLite (hoaks_system.db) & CRUD
├── ml_engine.py            # Modul pelatihan & prediksi TF-IDF + Passive-Aggressive PA-I
├── report_generator.py     # Modul ekspor laporan Excel (.xlsx) & PDF (.pdf)
├── requirements.txt        # Daftar pustaka Python yang dibutuhkan
├── README.md               # Panduan instalasi dan penggunaan
├── hoaks_system.db         # Database SQLite (dibuat otomatis saat aplikasi dijalankan)
├── models/                 # Artefak model hasil pelatihan (dibuat otomatis)
│   ├── pa1_model.joblib
│   ├── tfidf_vectorizer.joblib
│   └── metrics.json
├── Data_latih.csv          # (Opsional) Dataset latih lokal untuk impor cepat
└── Data_uji.csv            # (Opsional) Dataset uji lokal untuk prediksi cepat
```

---

## Arsitektur Model & Pipeline

- **Preprocessing:** Penggabungan kolom `judul + " " + narasi` (deteksi kolom *case-insensitive*).
- **Split Data:** `train_test_split(test_size=0.2, random_state=42, stratify=y)`.
- **Ekstraksi Fitur:** `TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, norm="l2")` di-`fit_transform` hanya pada data latih.
- **Klasifikasi:** `SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, max_iter=1000, tol=0.001, shuffle=True, random_state=42, fit_intercept=True)` (pengganti resmi PA-I di `scikit-learn` 1.8+).

---

## Panduan Instalasi & Menjalankan Program

### 1. Instalasi Dependensi
Pastikan Python 3.10+ sudah terpasang, lalu jalankan perintah berikut di terminal pada folder proyek:

```powershell
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi GUI Streamlit
```powershell
streamlit run app.py
```

Aplikasi akan otomatis membuat file database `hoaks_system.db` beserta tabel `dataset_latih` dan `riwayat_prediksi`.

---

## Urutan Penggunaan Aplikasi

1. **Input & Import Data**
   - Impor file `.csv` atau `.xlsx` (minimal 100 baris dengan kolom `judul`, `narasi`, `label`), klik **Impor Otomatis Data_latih.csv dari Folder Lokal** (jika tersedia), atau tambahkan data satu per satu melalui **Form Input Manual**.
2. **Proses & Prediksi (PA-I)**
   - Klik **Latih Model PA-I dari Database** untuk melatih model dari data SQLite dan menyimpan artefak ke folder `models/`.
   - Gunakan tab **Prediksi Satuan** atau **Prediksi Batch** untuk menguji berita; seluruh hasil otomatis tersimpan ke tabel `riwayat_prediksi`.
3. **Dashboard**
   - Pantau rekapan jumlah data di database, grafik distribusi label, Confusion Matrix, serta metrik evaluasi model (Accuracy, Precision, Recall, F1-Score).
4. **Output Laporan**
   - Filter riwayat prediksi berdasarkan kelas (`Semua`, `0`, atau `1`) dan unduh laporan melalui tombol **Download Laporan Excel (.xlsx)** atau **Download Laporan PDF (.pdf)**.
