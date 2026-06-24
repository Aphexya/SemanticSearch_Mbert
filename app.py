"""
============================================================
 SISTEM REKOMENDASI RESTORAN — mBERT + KNN
 Kelompok 2 | Penambangan Teks D | UTM 2026
============================================================
Cara jalankan:
  streamlit run app.py

Pastikan folder 'model_assets/' berisi:
  - df_madrid_train.pkl
  - df_barcelona_train.pkl
  - knn_madrid.pkl
  - knn_barcelona.pkl
  - embeddings_madrid_train.npy
  - embeddings_barcelona_train.npy
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import re
import torch
from transformers import BertTokenizer, BertModel

# ─────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Rekomendasi Restoran Spanyol",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS KUSTOM
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* Card restoran */
.resto-card {
    background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3e 100%);
    border: 1px solid #3a3a5c;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
    transition: border-color 0.2s;
}
.resto-card:hover { border-color: #7c6af7; }
.rank-badge {
    display: inline-block;
    background: linear-gradient(90deg, #7c6af7, #a78bfa);
    color: white;
    border-radius: 50%;
    width: 32px; height: 32px;
    text-align: center;
    line-height: 32px;
    font-weight: 700;
    font-size: 15px;
    margin-right: 10px;
}
.resto-name { font-size: 18px; font-weight: 700; color: #e2e8f0; }
.meta-row { color: #94a3b8; font-size: 13px; margin-top: 6px; }
.review-snippet {
    color: #cbd5e1;
    font-size: 13px;
    font-style: italic;
    margin-top: 10px;
    border-left: 3px solid #7c6af7;
    padding-left: 10px;
    line-height: 1.6;
}
.dist-badge {
    display: inline-block;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 12px;
    color: #94a3b8;
    margin-top: 8px;
}
/* Header */
.main-header {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    padding: 28px 32px;
    border-radius: 16px;
    margin-bottom: 28px;
}
.main-header h1 { color: white; margin: 0; font-size: 26px; }
.main-header p  { color: #c4b5fd; margin: 6px 0 0; font-size: 14px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL & ASET (di-cache agar hanya sekali)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="⏳ Memuat model mBERT... (hanya sekali, harap tunggu)")
def load_mbert():
    """Load tokenizer dan model mBERT dari HuggingFace (cached di RAM)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Menggunakan string yang sesuai dengan folder model_assets kelompokmu
    tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
    model = BertModel.from_pretrained("google-bert/bert-base-multilingual-cased").to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource(show_spinner="📦 Memuat aset model KNN & database restoran...")
def load_assets():
    """Load KNN model, DataFrame train, dan embedding matrix dari file .pkl & .npy."""
    base = "model_assets"

    # ── KNN models ──
    with open(f"{base}/knn_madrid.pkl", "rb") as f:
        knn_madrid = pickle.load(f)
    with open(f"{base}/knn_barcelona.pkl", "rb") as f:
        knn_barcelona = pickle.load(f)

    # ── DataFrame train ──
    with open(f"{base}/df_madrid_train.pkl", "rb") as f:
        df_madrid = pickle.load(f)
    with open(f"{base}/df_barcelona_train.pkl", "rb") as f:
        df_barcelona = pickle.load(f)

    # ── Embedding matrix ──
    emb_madrid    = np.load(f"{base}/embeddings_madrid_train.npy")
    emb_barcelona = np.load(f"{base}/embeddings_barcelona_train.npy")

    return knn_madrid, knn_barcelona, df_madrid, df_barcelona, emb_madrid, emb_barcelona


# ── EKSEKUSI PEMANGGILAN FUNGSI CACHE (Ganti baris lama dengan ini) ──
tokenizer, model, device = load_mbert()
knn_madrid, knn_barcelona, df_madrid, df_barcelona, embeddings_madrid, embeddings_barcelona = load_assets()

# ─────────────────────────────────────────────
# FUNGSI UTAMA
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Preprocessing teks query (sama seperti di notebook)."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z\sáéíóúñ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def mean_pooling(model_output, attention_mask):
    """Mean Pooling — mengubah output token BERT → vektor kalimat 768-d."""
    token_embeddings    = model_output[0]
    mask_expanded       = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings      = torch.sum(token_embeddings * mask_expanded, 1)
    sum_mask            = torch.clamp(mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask


def get_query_embedding(query_text: str, tokenizer, model, device) -> np.ndarray:
    """Ubah teks query pengguna → vektor embedding 768-d menggunakan mBERT."""
    cleaned = clean_text(query_text)
    with torch.no_grad():
        encoded = tokenizer(
            [cleaned],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        output        = model(**encoded)
        embedding     = mean_pooling(output, encoded["attention_mask"])
    return embedding.cpu().numpy()


def cari_rekomendasi(
    query_text: str,
    kota: str,
    knn_madrid, knn_barcelona,
    df_madrid, df_barcelona,
    tokenizer, model, device,
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Pipeline lengkap: query teks → embedding → KNN search → Top-K hasil.
    Return DataFrame berisi kolom: rank, restaurant_name, distance, rating_review, review_snippet
    """
    # Pilih aset sesuai kota
    knn = knn_madrid    if kota == "Madrid"    else knn_barcelona
    df  = df_madrid     if kota == "Madrid"    else df_barcelona

    # 1. Embed query
    query_vec = get_query_embedding(query_text, tokenizer, model, device)

    # 2. KNN search — Euclidean distance
    distances, indices = knn.kneighbors(query_vec, n_neighbors=top_k)

    # 3. Susun hasil
    hasil = []
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
        nama     = df["restaurant_name"].iloc[idx].replace("_", " ").title()
        rating   = df["rating_review"].iloc[idx]
        # Ambil 200 karakter pertama teks ulasan sebagai snippet
        snippet  = df["review_clean"].iloc[idx][:220].strip() + "..."
        hasil.append({
            "rank":            rank,
            "restaurant_name": nama,
            "distance":        round(dist, 4),
            "rating_review":   round(rating, 2),
            "review_snippet":  snippet,
        })

    return pd.DataFrame(hasil)


def bintang(rating: float) -> str:
    """Ubah rating numerik → emoji bintang."""
    full  = int(round(rating))
    return "⭐" * full + "☆" * (5 - full) + f"  ({rating:.1f})"


# ─────────────────────────────────────────────
# LOAD SEMUA ASET
# ─────────────────────────────────────────────
tokenizer, model, device = load_mbert()

try:
    knn_madrid, knn_barcelona, df_madrid, df_barcelona, emb_madrid, emb_barcelona = load_assets()
    aset_ok = True
except FileNotFoundError as e:
    aset_ok = False
    err_msg = str(e)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    kota_pilih = st.selectbox(
        "🏙️ Pilih Kota Target",
        ["Madrid", "Barcelona"],
        help="Data Madrid dan Barcelona diproses secara terpisah (strict separation).",
    )
    top_k = st.slider("📋 Jumlah Rekomendasi (Top-K)", min_value=3, max_value=10, value=5)

    st.markdown("---")
    st.markdown("### 📊 Info Dataset")
    if aset_ok:
        df_info = df_madrid if kota_pilih == "Madrid" else df_barcelona
        st.metric("Total Restoran (Train)", f"{len(df_info):,}")
        emb_info = emb_madrid if kota_pilih == "Madrid" else emb_barcelona
        st.metric("Dimensi Embedding", f"{emb_info.shape[1]}‑d")
    st.markdown("---")
    st.markdown("""
    **Model:** `bert-base-multilingual-cased`  
    **Algoritma:** K-Nearest Neighbors  
    **Metrik Jarak:** Euclidean Distance  
    **Pooling:** Mean Pooling  
    ---
    *Penambangan Teks D — UTM 2026*  
    Kelompok 2
    """)

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🍽️ Sistem Rekomendasi Restoran Spanyol</h1>
  <p>Berbasis Semantic Similarity menggunakan Multilingual-BERT (mBERT) + K-Nearest Neighbors (KNN)</p>
</div>
""", unsafe_allow_html=True)

# Tampilkan error jika aset tidak ditemukan
if not aset_ok:
    st.error(f"""
    **❌ File aset tidak ditemukan:** `{err_msg}`

    Pastikan kamu sudah menjalankan **Colab notebook** dan menyimpan file berikut
    ke dalam folder `model_assets/` di direktori yang sama dengan `app.py`:

    ```
    model_assets/
    ├── knn_madrid.pkl
    ├── knn_barcelona.pkl
    ├── df_madrid_train.pkl
    ├── df_barcelona_train.pkl
    ├── embeddings_madrid_train.npy
    └── embeddings_barcelona_train.npy
    ```

    **Cara generate file-file ini:** Jalankan cell [SIMPAN ASET] di notebook Colab
    (lihat file `save_assets.py` yang disertakan).
    """)
    st.stop()

# ── Input Query ──
st.markdown(f"### 🔍 Cari Restoran di **{kota_pilih}**")

col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        label="Deskripsikan restoran yang kamu inginkan:",
        placeholder="Contoh: cozy italian restaurant with good pasta and romantic atmosphere",
        label_visibility="collapsed",
    )
with col_btn:
    tombol = st.button("🔍 Cari", use_container_width=True, type="primary")

# Contoh query cepat
st.markdown("**💡 Coba contoh query:**")
col_q1, col_q2, col_q3 = st.columns(3)
with col_q1:
    if st.button("🥘 Paella & Seafood"):
        query  = "fresh seafood paella with great ocean view"
        tombol = True
with col_q2:
    if st.button("🍷 Wine & Tapas"):
        query  = "cozy tapas bar with excellent wine selection"
        tombol = True
with col_q3:
    if st.button("🌿 Vegetarian"):
        query  = "healthy vegetarian and vegan friendly restaurant"
        tombol = True

# ── Proses & Tampilkan Hasil ──
if tombol and query.strip():
    with st.spinner(f"🤖 mBERT sedang memproses query & mencari {top_k} restoran terbaik di {kota_pilih}..."):
        hasil_df = cari_rekomendasi(
            query_text    = query,
            kota          = kota_pilih,
            knn_madrid    = knn_madrid,
            knn_barcelona = knn_barcelona,
            df_madrid     = df_madrid,
            df_barcelona  = df_barcelona,
            tokenizer     = tokenizer,
            model         = model,
            device        = device,
            top_k         = top_k,
        )

    st.markdown(f"---\n### 🏆 Top-{top_k} Rekomendasi Restoran di {kota_pilih}")
    st.caption(f'Hasil untuk query: *"{query}"*')

    # Tampilkan kartu per restoran
    for _, row in hasil_df.iterrows():
        st.markdown(f"""
        <div class="resto-card">
            <span class="rank-badge">{row['rank']}</span>
            <span class="resto-name">{row['restaurant_name']}</span>
            <div class="meta-row">
                {bintang(row['rating_review'])}
                &nbsp;&nbsp;|&nbsp;&nbsp;
                <span class="dist-badge">📐 Euclidean Distance: {row['distance']:.4f}</span>
            </div>
            <div class="review-snippet">"{row['review_snippet']}"</div>
        </div>
        """, unsafe_allow_html=True)

    # Tabel ringkasan
    with st.expander("📊 Lihat tabel ringkasan hasil"):
        tampil = hasil_df[["rank", "restaurant_name", "rating_review", "distance"]].copy()
        tampil.columns = ["Peringkat", "Nama Restoran", "Rating Rata-rata", "Euclidean Distance"]
        st.dataframe(tampil, use_container_width=True, hide_index=True)

elif tombol and not query.strip():
    st.warning("⚠️ Tolong isi query terlebih dahulu.")