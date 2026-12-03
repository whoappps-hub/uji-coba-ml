# Flow Proyek Web Prediksi Keberhasilan UMKM

Dokumen ini menjelaskan struktur web, alur kerja aplikasi, dataset, dan pembagian isi kode pada setiap file. Dokumen disusun untuk membantu anggota Kelompok 2 menyusun laporan tugas mata kuliah Machine Learning.

## 1. Ringkasan Proyek

- **Nama proyek**: Verdeo UMKM - Web Prediksi Keberhasilan UMKM
- **Kelompok**: Kelompok 2
- **Anggota**:
  - Achmad Naufal Arifin
  - Umi Afrida Lestari
  - Adila Putri Anjani
  - Khoirunnisa Dwi Saputri
- **Bidang**: Ekonomi/Bisnis (UMKM)
- **Tujuan**: Memprediksi peluang keberhasilan UMKM berdasarkan 12 fitur profil pemilik, kesiapan usaha, dan pemasaran.
- **Output**: Aplikasi web Flask yang menerima input fitur dan menampilkan hasil prediksi dari model machine learning.
- **Model terpilih**: Logistic Regression (`class_weight='balanced'`)
- **Threshold keputusan**: 0.7673 (dipilih dari analisis precision-recall, bukan default 0.5)

> **Catatan penting**: Hasil prediksi adalah estimasi statistik berbasis data historis, bukan jaminan keberhasilan usaha.

## 2. Struktur Folder Proyek

```text
web_prediktif/
├── app.py                          # Aplikasi Flask (route web + API prediksi)
├── flow.md                         # Dokumen alur/penjelasan proyek (file ini)
├── README.md                       # Dokumentasi proyek
├── requirements.txt                # Daftar dependensi Python
├── data/
│   └── umkm_success_prediction_with_success.csv   # Dataset utama
├── models/
│   ├── confusion_matrix.png        # Gambar confusion matrix model terpilih
│   ├── metrics.json                # Metrik evaluasi, threshold, info dataset
│   ├── model.joblib                # Pipeline model terpilih yang disimpan
│   └── roc_curve.png               # Gambar ROC curve model terpilih
├── notebooks/
│   ├── 01_eda_modeling.ipynb       # Notebook EDA (dapat dijalankan ulang)
│   ├── eda_age_success.png         # Visualisasi EDA
│   ├── eda_correlation.png         # Heatmap korelasi
│   ├── eda_industry_success.png    # Visualisasi EDA
│   └── eda_target.png              # Distribusi target
├── src/
│   └── train.py                    # Script training model reproducible
└── templates/
    └── index.html                  # Template halaman web utama (UI + JS)
```

## 3. Penjelasan Web

### 3.1. Fungsi Web

Web ini digunakan untuk:
1. Menampilkan informasi proyek, dataset, alur pengembangan, dan performa model.
2. Menerima input 12 fitur UMKM dari pengguna.
3. Mengirim input ke backend Flask (`POST /predict`).
4. Menjalankan prediksi menggunakan model `model.joblib`.
5. Menampilkan hasil: label (Berpotensi sukses / Kurang berpotensi sukses), probabilitas, gauge diagram, dan faktor paling berpengaruh.

### 3.2. Alur Pengguna (User Flow)

1. Pengguna membuka halaman utama (`/`).
2. Pengguna membaca ringkasan proyek dan mengisi form prediksi.
3. Pengguna menekan tombol **"Hitung prediksi"**.
4. JavaScript di `index.html` mengumpulkan nilai 12 fitur dan mengirim JSON ke endpoint `/predict`.
5. Flask memvalidasi input, mengubahnya menjadi DataFrame, lalu memanggil `pipeline.predict_proba(...)`.
6. Backend menghitung label berdasarkan threshold 0.7673.
7. Backend melakukan simulasi perubahan fitur biner kunci (Business_Plan, Financial_Record_Keeping, Initial_Capital, Internet_Usage, Partnership) untuk melihat dampaknya terhadap probabilitas.
8. Backend mengembalikan JSON: label, probability, threshold, factors.
9. Frontend menampilkan status, gauge, dan bar dampak faktor.

### 3.3. Struktur Tampilan Halaman (index.html)

Halaman menggunakan satu halaman scroll dengan anchor menu:

| Section | ID | Isi | Warna/Latar |
|---|---|---|---|
| Navbar | - | Logo Verdeo UMKM, menu anchor, tombol tema, tombol "Coba prediksi" | Cream transparan |
| Hero | `#top` | Judul utama, deskripsi, CTA, ilustrasi blob + vas daun (SVG) | Cream |
| Fitur | `#fitur` | 4 kartu faktor: Profil pemilik, Pengalaman, Kesiapan usaha, Pemasaran & jaringan | Olive |
| Prediksi | `#prediksi` | Form 12 fitur (kiri) + hasil prediksi/gauge/faktor (kanan, sticky) | Cream |
| Dataset | `#dataset` | 4 statistik: jumlah baris, jumlah fitur, persen sukses, nilai kosong | Sand |
| Alur | `#alur` | 5 langkah: Eksplorasi, Olah data, Latih, Evaluasi, Prediksi | Cream |
| Model | `#model` | Tabel perbandingan 4 model + gambar confusion matrix + ROC curve | Sand |
| Penutup | `#penutup` | Identitas Kelompok 2, anggota, sumber dataset | Terakota |
| Footer | - | Nama proyek dan disclaimer | Gelap |

### 3.4. Fitur UI/UX

- **Desain**: Botanical-organik (cream, sand, olive, terra), font Cormorant Garamond + Jost.
- **Responsif**: Grid berubah menjadi 1 kolom pada layar kecil.
- **Dark mode**: Mendukung `prefers-color-scheme` dan toggle tema manual.
- **Diagram hasil**: Gauge SVG probabilitas dan bar chart dampak faktor.
- **Aksesibilitas dasar**: label form, `aria-live` pada hasil, fokus terlihat, `prefers-reduced-motion`.
- **Validasi**: Validasi range input di frontend (HTML min/max) dan backend (Flask).

## 4. Dataset

### 4.1. Sumber dan Identitas

- **File**: `data/umkm_success_prediction_with_success.csv`
- **Jumlah baris**: 250
- **Jumlah kolom**: 13 (12 fitur + 1 target)
- **Missing value**: 0
- **Duplikat**: 0 (berdasarkan pengecekan EDA)
- **Target**: `Success` (0 = Tidak sukses, 1 = Sukses)
- **Distribusi target**: 188 tidak sukses (75.2%) dan 62 sukses (24.8%) — *imbalanced*.

### 4.2. Daftar Fitur

| Fitur | Tipe | Rentang/Nilai | Keterangan |
|---|---|---:|---|
| `Age` | Numerik | 18-60 | Usia pemilik usaha |
| `Education` | Ordinal | 1-5 | Tingkat pendidikan (label UI: asumsi) |
| `Initial_Capital` | Biner | 0/1 | Modal awal |
| `Financial_Record_Keeping` | Biner | 0/1 | Pencatatan keuangan |
| `Internet_Usage` | Biner | 0/1 | Penggunaan internet |
| `Business_Plan` | Biner | 0/1 | Rencana bisnis |
| `Marketing_Effort` | Ordinal | 1-7 | Upaya pemasaran |
| `Partnership` | Biner | 0/1 | Kemitraan |
| `Parent_Business_Experience` | Biner | 0/1 | Pengalaman bisnis orang tua |
| `Industry_Experience` | Numerik | 0-20 | Pengalaman industri (tahun) |
| `Owner_Gender` | Biner | 0/1 | Gender pemilik (asumsi encoding) |
| `Professional_Advice` | Ordinal | 1-7 | Saran/konsultasi profesional |
| `Success` | Target biner | 0/1 | Keberhasilan UMKM |

### 4.3. Temuan EDA Utama

1. Dataset bersih (tidak ada missing/duplikat), tetapi ukurannya kecil (250 baris).
2. Kelas target tidak seimbang (24.8% sukses), sehingga evaluasi tidak cukup memakai accuracy.
3. Fitur kesiapan usaha paling berkorelasi positif dengan sukses: `Business_Plan`, `Initial_Capital`, `Financial_Record_Keeping`, `Internet_Usage`.
4. `Industry_Experience` cenderung lebih tinggi pada UMKM sukses.
5. `Age` dan `Owner_Gender` tidak menunjukkan perbedaan kuat pada data ini.

## 5. Breakdown Kode per File

### 5.1. `app.py` - Backend Flask

**Peran**: Menjalankan web, memuat model, melayani halaman utama, melayani aset model, dan menangani prediksi.

**Bagian penting**:

- **Import & inisialisasi**:
  - `Flask`, `render_template`, `request`, `jsonify`, `send_from_directory`.
  - `joblib` untuk memuat model, `pandas` untuk membuat DataFrame input, `json` untuk metrics.
- **Load model dan metrics saat startup**:
  - `MODEL_PATH = models/model.joblib`
  - `METRICS_PATH = models/metrics.json`
  - `best_threshold` diambil dari metrics (fallback 0.5).
- **Konstanta fitur**:
  - `FEATURE_NAMES`: daftar fitur dataset.
  - `PIPELINE_COLUMN_ORDER`: urutan kolom yang dikirim ke pipeline (harus sesuai dengan fitur training).
  - `DECISION_FEATURES`: fitur biner yang disimulasikan untuk faktor dampak.
- **Route `GET /`**:
  - Render `templates/index.html`.
  - Mengirim `metrics` dan `feature_names` ke template.
- **Route `GET /model-assets/<filename>`**:
  - Menyajikan file gambar dari folder `models/` (confusion matrix, ROC curve).
- **Route `POST /predict`**:
  1. Ambil JSON request.
  2. Validasi tipe dan range nilai (Age 18-60, Education 1-5, Industry_Experience 0-20, ordinal 1-7, biner 0/1).
  3. Buat DataFrame dengan kolom sesuai `PIPELINE_COLUMN_ORDER`.
  4. Prediksi probabilitas: `pipeline.predict_proba(feature_df)[0,1]`.
  5. Tentukan label dengan threshold: `Sukses` jika `prob >= best_threshold`.
  6. Simulasi faktor: ubah nilai fitur biner keputusan ke lawannya, hitung delta probabilitas.
  7. Urutkan faktor berdasarkan dampak absolut terbesar.
  8. Kembalikan JSON response.

**Contoh response `/predict`**:

```json
{
  "label": "Sukses",
  "probability": 94.8,
  "threshold": 0.7673,
  "probability_text": "95%",
  "factors": [
    {"name": "Business_Plan", "value": "-41.4%", "description": "..."}
  ]
}
```

### 5.2. `src/train.py` - Training & Evaluasi Model

**Peran**: Melatih model secara reproducible, mengevaluasi, memilih model terbaik, dan menyimpan artefak.

**Alur kode**:

1. **Load data** dari `data/umkm_success_prediction_with_success.csv`.
2. **Pisahkan X dan y**: `X = df.drop('Success')`, `y = df['Success']`.
3. **Definisi grup fitur**:
   - Numerik: `Age`, `Industry_Experience`.
   - Ordinal: `Education`, `Marketing_Effort`, `Professional_Advice`.
   - Biner: `Initial_Capital`, `Financial_Record_Keeping`, `Internet_Usage`, `Business_Plan`, `Partnership`, `Parent_Business_Experience`, `Owner_Gender`.
4. **Preprocessing dengan `ColumnTransformer`**:
   - `StandardScaler` untuk numerik.
   - `OrdinalEncoder` untuk ordinal (kategori eksplisit).
   - `passthrough` untuk biner.
   - Semua dalam pipeline agar tidak terjadi data leakage.
5. **Split data**: `train_test_split(test_size=0.2, stratify=y, random_state=42)`.
6. **Model yang dibandingkan** (4 model):
   - Logistic Regression (`class_weight='balanced'`, `solver='lbfgs'`)
   - Random Forest (`class_weight='balanced'`, `n_estimators=200`)
   - Gradient Boosting (`n_estimators=200`, `learning_rate=0.05`)
   - SVM (`class_weight='balanced'`, `probability=True`, RBF)
7. **Evaluasi**:
   - Prediksi probabilitas di test set.
   - Hitung F1, Recall, Precision, ROC-AUC.
   - Cari **threshold terbaik** dari precision-recall curve (berdasarkan F1).
   - Hitung PR-AUC.
   - Confusion matrix pada threshold terbaik.
   - Stratified K-Fold CV (k=5) pada train set.
8. **Pilih model terbaik**: berdasarkan `mean_cv_f1` tertinggi.
9. **Simpan artefak**:
   - `models/model.joblib`
   - `models/metrics.json`
   - `models/confusion_matrix.png`
   - `models/roc_curve.png`

**Hasil evaluasi (dari metrics.json saat ini)**:

| Model | F1 | Recall | Precision | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (terpilih) | 0.9167 | 0.9167 | 0.9167 | 0.9803 |
| Random Forest | 0.8000 | 0.8333 | 0.7692 | 0.9386 |
| Gradient Boosting | 0.7407 | 0.8333 | 0.6667 | 0.9167 |
| SVM | 0.7000 | 0.5833 | 0.8750 | 0.8925 |

### 5.3. `templates/index.html` - Frontend Web

**Peran**: Tampilan utama web, form input, hasil prediksi, visualisasi, dan interaksi JavaScript.

**Struktur utama**:

- **Head**: Meta viewport, Google Fonts, CSS inline (design tokens, layout, responsive, dark mode).
- **Navbar**: Navigasi anchor + toggle tema.
- **Hero**: Judul, CTA, ilustrasi SVG.
- **Fitur**: 4 kartu penjelas faktor.
- **Prediksi**:
  - Form 12 input (Age, Industry_Experience, Education, Owner_Gender, Initial_Capital, Financial_Record_Keeping, Internet_Usage, Business_Plan, Marketing_Effort, Partnership, Parent_Business_Experience, Professional_Advice).
  - Tombol submit dan reset.
  - Card hasil: status, deskripsi, gauge SVG, threshold, model, bar faktor.
- **Dataset**: Statistik dari `{{ metrics.* }}`.
- **Alur**: 5 langkah proses ML.
- **Model**: Tabel perbandingan dari `metrics.model_comparison`, gambar confusion matrix dan ROC curve.
- **Penutup/Footer**: Identitas Kelompok 2 dan disclaimer.

**JavaScript penting**:

- `FIELDS`: daftar 12 nama field yang dikirim ke API.
- `setGauge(prob)`: mengatur `stroke-dashoffset` gauge SVG dan warna berdasarkan threshold.
- `renderFactors(factors)`: membuat bar dampak faktor dari response API.
- `form.submit`: `fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)})`.
- **Theme toggle**: simpan pilihan tema di `localStorage`.

### 5.4. `models/metrics.json` - Sumber Data Metrik Web

**Peran**: Menyimpan hasil evaluasi dan metadata dataset yang dibaca oleh web.

**Field penting**:
- `dataset_rows`, `dataset_columns`, `feature_count`, `positive_percent`, `missing_count`
- `model_terpilih`, `threshold`
- `f1_score`, `recall`, `precision`, `roc_auc`, `pr_auc`
- `mean_cv_f1`, `std_cv_f1`
- `confusion_matrix`, `support`
- `model_comparison` (4 model)
- `confusion_matrix_image`, `roc_curve_image`

File ini membuat web tidak hardcode angka evaluasi.

### 5.5. `models/model.joblib` - Model Produksi

**Peran**: Pipeline sklearn yang sudah dilatih (preprocessing + classifier). File ini dimuat oleh `app.py` saat server start untuk melayani prediksi.

### 5.6. `notebooks/01_eda_modeling.ipynb` - Notebook EDA

**Peran**: Menunjukkan proses eksplorasi data awal secara interaktif (load data, cek missing/duplikat, distribusi target, statistik fitur, korelasi, temuan). Berguna sebagai bukti proses analisis di laporan.

### 5.7. `requirements.txt` - Dependensi

**Peran**: Daftar library yang dibutuhkan untuk menjalankan training dan web.

Isi utama:
- `flask`, `gunicorn` - web server/deploy
- `pandas`, `numpy` - olah data
- `scikit-learn`, `imbalanced-learn`, `joblib` - ML pipeline/model
- `matplotlib`, `seaborn` - visualisasi EDA/evaluasi

### 5.8. `README.md` - Dokumentasi Singkat

**Peran**: Petunjuk cepat instalasi, training, menjalankan app, hasil evaluasi, keterbatasan, dan identitas kelompok.

## 6. Cara Menjalankan Proyek

```bash
# 1. Install dependensi
pip install -r requirements.txt

# 2. (Opsional) Latih ulang model
python src/train.py

# 3. Jalankan web
python app.py
```

Buka `http://127.0.0.1:5000`.

## 7. Endpoint API

### `GET /`
Mengembalikan halaman web utama.

### `GET /model-assets/<filename>`
Mengembalikan file gambar model dari folder `models/` (contoh: `confusion_matrix.png`).

### `POST /predict`
Menerima JSON 12 fitur dan mengembalikan hasil prediksi.

**Contoh request body**:

```json
{
  "Age": 35,
  "Education": 3,
  "Initial_Capital": 1,
  "Financial_Record_Keeping": 1,
  "Internet_Usage": 1,
  "Business_Plan": 1,
  "Marketing_Effort": 5,
  "Partnership": 0,
  "Parent_Business_Experience": 0,
  "Industry_Experience": 8,
  "Owner_Gender": 1,
  "Professional_Advice": 4
}
```

## 8. Keterbatasan dan Catatan Laporan

1. **Dataset kecil (250 baris)**: model dapat sensitif terhadap variasi data.
2. **Imbalanced class**: hanya 24.8% kelas sukses, sehingga dipakai metrik F1/Recall/Precision/ROC-AUC/PR-AUC.
3. **Threshold bukan 0.5**: threshold 0.7673 dipilih berdasarkan precision-recall untuk menyeimbangkan trade-off.
4. **Asumsi encoding**: label Education 1-5 dan Owner_Gender 0/1 di UI adalah asumsi tampilan; perlu disesuaikan jika sumber dataset resmi menyatakan berbeda.
5. **Bukan alat diagnosis pasti**: hasil web adalah pendukung keputusan, bukan jaminan keberhasilan UMKM.