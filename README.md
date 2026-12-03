# Prediksi Keberhasilan UMKM

Web prediktif sederhana untuk memprediksi keberhasilan Usaha Mikro Kecil Menengah (UMKM) menggunakan Machine Learning.

## 📋 Tentang Proyek

- **Kelompok**: Kelompok 2, Mata Kuliah Machine Learning
- **Topik**: Prediksi keberhasilan UMKM
- **Dataset**: `data/umkm_success_prediction_with_success.csv` (250 baris, 13 kolom)
- **Target**: `Success` (0=Tidak Sukses, 1=Sukses) - tidak seimbang (75.2% vs 24.8%)

### Sumber Dataset

Dataset ini berasal dari Kaggle, melalui tesis S1 Universitas Malikussaleh (2025) yang mengumpulkan 12 atribut karakteristik UMKM di Indonesia. Dataset terdiri dari 250 catatan tanpa nilai missing. Fitur mencakup demografi pemilik, kapital awal, rencana bisnis, pengalaman, dan faktor digital.

**Link resmi**: [Tesis UMKM di Rama UNIMAL](https://rama.unimal.ac.id/id/eprint/15121)

> **Catatan Penting**: Dataset ini bersifat survei dan mungkin bersifat sintetis. Hasil prediksi adalah estimasi statistik, bukan jaminan keberhasilan usaha. Dengan 250 baris data dan kelas imbalance (24.8% positif), akurasi model terbatas dan harus dijadikan sebagai referensi estimation saja.

## � Struktur Proyek

```
umkm-prediction/
├── data/umkm_success_prediction_with_success.csv
├── design/umkm_web_preview.html        # referensi desain (tidak diedit)
├── notebooks/01_eda_modeling.ipynb     # EDA & modeling (bisa dijalankan dari atas)
├── src/train.py                        # Training reproducible (hasilkan model.joblib + metrics.json)
├── models/
│   ├── model.joblib                      # Pipeline terbaik (Logistic Regression)
│   ├── metrics.json                      # Metrik + threshold + info dataset
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── app.py                              # Flask API + halaman utama
├── templates/index.html                  # Halaman web (desain botanical-organik)
├── static/css/style.css
├── static/js/app.js
├── requirements.txt
└── README.md
```

## 🚀 Cara Menjalankan

### 1. Install dependensi

```bash
pip install -r requirements.txt
```

### 2. Latih model (satu kali)

```bash
python src/train.py
```

akan menghasilkan:
- `models/model.joblib` - Pipeline terbaik (Logistic Regression)
- `models/metrics.json` - Metrik evaluasi + threshold
- `models/confusion_matrix.png` - Gambar confusion matrix
- `models/roc_curve.png` - Gambar ROC curve

### 3. Jalankan Aplikasi Flask

```bash
python app.py
```

Aplikasi akan berjalan di `http://127.0.0.1:5000`

### 4. Akses di browser

Buka `http://localhost:5000` untuk menggunakan antarmuka prediksi.

## 📊 Hasil Evaluasi

| Metrik | Nilai |
|--------|-------|
| **Model Terpilih** | Logistic Regression |
| **F1 Score (threshold optimal)** | 0.9167 |
| **Recall** | 0.9167 |
| **Precision** | 0.9167 |
| **ROC-AUC** | 0.9803 |
| **PR-AUC** | 0.8415 |
| **Threshold** | 0.7673 |
| **CV F1 Mean** | 0.7915 ± 0.0905 |
| **Confusion Matrix** | TN: 37, FP: 1, FN: 1, TP: 11 |
| **Dataset Size** | 250 baris, 13 fitur |
| **Kelas Positif** | 24.8% |

## 🔍 Fitur yang Paling Berpengaruh

Berdasarkan korelasi dan koefisien model, fitur dengan dampak paling kuat terhadap keberhasilan UMKM:

1. **Business Plan** (memiliki rencana bisnis) - kemungkinan sukses +31%
2. **Initial Capital** (memiliki modal awal) - kemungkinan sukses +29%
3. **Financial Record Keeping** (mencatat keuangan) - kemungkinan sukses +28%
4. **Internet Usage** (memanfaatkan internet) - kemungkinan sukses +26%

Fitur lain seperti usia, gender, dan pengalaman memiliki dampak lebih kecil atau tidak signifikan.

## ⚠️ Keterbatasan

- **Dataset kecil**: hanya 250 baris data, hasil perlu divisualisasikan dengan berhati-hatil
- **Klas imbalance**: kelas positif hanya 24.8%, metrik evaluasi fokus pada F1/Recall/Precision, bukan akurasi
- **Model estimasi**: prediksi adalah estimasi statistik, bukan jaminan keberhasilan usaha
- **Fitur bersifat survei**: beberapa fitur didasarkan pada pengaporan sendiri pelaku usaha

## 📦 Deployment

Aplikasi dapat dideploy ke:
- **Render.com** atau **PythonAnywhere** dengan perintah `gunicorn app:app`
- **Hugging Face Spaces** untuk sharing interaktif

## Anggota Kelompok 2

- Achmad Naufal Arifin
- Umi Afrida Lestari
- Adila Putri Anjani
- Khoirunnisa Dwi Saputri

## 📜 Lisensi

Proyek ini dibuat untuk tujuan akademik mata kuliah Machine Learning.