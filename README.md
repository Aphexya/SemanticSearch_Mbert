# Sistem Rekomendasi Restoran Spanyol (mBERT + KNN)

## Deskripsi Singkat
Aplikasi rekomendasi restoran Spanyol berbasis **semantic similarity** menggunakan:
- **Multilingual-BERT (mBERT)** untuk membentuk embedding teks (fitur multilingual)
- **K-Nearest Neighbors (KNN)** untuk mencari restoran terdekat berdasarkan jarak embedding

Data dan model **dipisahkan per kota**:
- **Madrid**: `knn_madrid.pkl`, `df_madrid_train.pkl`, `embeddings_madrid_train.npy`
- **Barcelona**: `knn_barcelona.pkl`, `df_barcelona_train.pkl`, `embeddings_barcelona_train.npy`

## Teknologi yang Digunakan
- **Streamlit** (UI aplikasi)
- **mBERT** dari HuggingFace (`google-bert/bert-base-multilingual-cased`)
- **Mean Pooling** untuk mengubah output token BERT menjadi embedding kalimat
- **KNN (Euclidean Distance)** untuk rekomendasi

## Struktur Folder (Wajib)
Pastikan aplikasi dijalankan dari direktori yang berisi `app.py` dan folder `model_assets/` dengan file-file berikut:

```text
model_assets/
├── df_madrid_train.pkl
├── df_barcelona_train.pkl
├── knn_madrid.pkl
├── knn_barcelona.pkl
├── embeddings_madrid_train.npy
└── embeddings_barcelona_train.npy
```

## Cara Menjalankan
1. Aktifkan environment Python (opsional, jika Anda memakai venv/conda)
2. Install dependency:
```bash
pip install -r requirements.txt
```

3. Jalankan aplikasi:
```bash
streamlit run app.py
```

## Cara Kerja Metode (mBERT + KNN)
### 1) Preprocessing Teks Query
Fungsi cleaning pada aplikasi:
- mengubah teks menjadi lowercase
- menghapus URL (`http...` / `www...`)
- menghapus karakter selain huruf Latin dan spasi (termasuk membatasi karakter ke regex yang digunakan)

### 2) Embedding Query dengan mBERT
- Tokenisasi menggunakan `BertTokenizer`
- Model menghasilkan embedding token dari `BertModel`
- Dilakukan **mean pooling** menggunakan `attention_mask`
- Hasil akhir adalah vektor embedding (dimensi sesuai model, kemudian digunakan untuk KNN)

### 3) Rekomendasi dengan KNN (Euclidean)
- Pilih kota: **Madrid** atau **Barcelona**
- Ambil KNN & data train sesuai kota tersebut
- Cari **Top-K** restoran terdekat menggunakan:
  - `knn.kneighbors(..., n_neighbors=top_k)` dengan jarak **Euclidean**
- Output yang ditampilkan:
  - **rank** (peringkat)
  - **restaurant_name**
  - **rating_review**
  - **distance** (Euclidean Distance)
  - **review_snippet** (ambil ~200+ karakter pertama dari `review_clean`)

## Output di UI
Di halaman utama:
- Anda memilih kota target (Madrid/Barcelona)
- Memasukkan deskripsi restoran yang diinginkan
- Menentukan jumlah rekomendasi (`top_k`)
- Aplikasi menampilkan kartu rekomendasi + tabel ringkasan.

## Contoh Penggunaan (Query Cepat)
Aplikasi juga menyediakan tombol contoh query seperti:
- **“🥘 Paella & Seafood”**
- **“🍷 Wine & Tapas”**
- **“🌿 Vegetarian”**

Anda dapat mengganti teks query dengan deskripsi restoran yang Anda inginkan (dalam bahasa apa pun—karena mBERT bersifat multilingual).

## Catatan Penting
- Jika file di `model_assets/` tidak ditemukan, aplikasi akan menampilkan error dan menghentikan proses (`st.stop()`).
- Model mBERT dan aset KNN/embedding diload menggunakan `st.cache_resource` agar tidak memuat ulang setiap interaksi UI.

---
Dibuat untuk tugas **Penambangan Teks** (Kelompok 2 | UTM 2026).
