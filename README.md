# Analisis Sentimen Review Gojek (Streamlit + SVM/TF-IDF)

Aplikasi web sederhana untuk memprediksi sentimen (Negatif / Netral / Positif)
dari review pengguna Gojek, menggunakan model `Pipeline(TfidfVectorizer + LinearSVC)`
yang sudah dilatih sebelumnya (`svm_tfidf_model.pkl`).

## Struktur Folder

```
gojek-sentiment-app/
├── app.py                     # Aplikasi utama Streamlit
├── requirements.txt           # Daftar dependency Python
├── README.md                  # Dokumentasi ini
├── model/
│   └── svm_tfidf_model.pkl    # Model terlatih (Pipeline sklearn: TF-IDF + LinearSVC)
├── utils/
│   ├── __init__.py
│   └── preprocessing.py       # Fungsi pembersihan teks sebelum prediksi
└── .streamlit/
    └── config.toml            # Tema warna aplikasi
```

## Cara Menjalankan

1. Buat virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```

4. Buka browser ke `http://localhost:8501`.

## Fitur

- **Prediksi Satu Review** — ketik/tempel satu review, langsung dapat label sentimen
  beserta grafik skor `decision_function` dari SVM.
- **Prediksi Batch (CSV)** — unggah file CSV berisi banyak review, pilih kolom teksnya,
  lalu dapatkan hasil prediksi untuk semua baris sekaligus, lengkap dengan grafik
  distribusi sentimen dan tombol unduh hasil.

## Catatan Penting

- Model ini adalah `LinearSVC`, yang **tidak menghasilkan probabilitas** seperti
  `predict_proba`. Sebagai gantinya, aplikasi menampilkan `decision_function`
  sebagai indikator seberapa yakin model terhadap suatu kelas.
- Mapping label (`0 = Negatif, 1 = Netral, 2 = Positif`) disimpulkan dari hasil
  pengujian terhadap model, **bukan dari metadata resmi model**. Jika saat training
  kamu memakai urutan label lain, ubah `LABEL_MAP` di `app.py`.
- Preprocessing di `utils/preprocessing.py` dibuat minimal (lowercase, hapus URL,
  angka, tanda baca). Jika model dilatih dengan preprocessing lain (misalnya
  stemming Sastrawi atau penghapusan stopword), sesuaikan fungsi `clean_text()`
  agar konsisten dengan proses training supaya akurasi tidak turun.

## Deployment

Aplikasi ini bisa langsung di-deploy ke **Streamlit Community Cloud**:
1. Push folder ini ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), hubungkan repo, pilih `app.py` sebagai entry point.
3. Pastikan `requirements.txt` ikut ter-commit.
# sentimen-gojek4
