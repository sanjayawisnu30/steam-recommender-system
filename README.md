# Steam Game Recommender

Aplikasi rekomendasi game Steam yang menggabungkan tiga komponen:

1. **Recommender System**: hybrid *content-based + collaborative filtering + popularitas* dari riwayat jam main user.
2. **Deep Learning (analisis sentimen)**: membaca ulasan terbaru Steam dan menilai tiap game (status *refund risk*), dipakai untuk mengurutkan ulang rekomendasi.
3. **Generative AI (Gemini + RAG)**: menulis ringkasan dan alasan rekomendasi hanya dari data yang diberikan (anti-halusinasi).

```text
 user / "mulai baru"
        │
        ▼
 Recommender (hybrid, 3 jalur: hybrid / light / cold start) ──► kandidat top-30 + skor ML
        │
        ▼
 Re-ranking:  0,70·ML + 0,30·sentimen DL − penalti risiko   ──► top-10 final (urutan terkunci)
        │
        ▼
 RAG (deskripsi, spek PC, kutipan ulasan) ──► Gemini ──► ringkasan + alasan per game (JSON tervalidasi)
        │
        ▼
 Aplikasi Streamlit: ringkasan + kartu game + tanya jawab  (+ 4 halaman breakdown per komponen)
```

GenAI hanya **menjelaskan**, tidak memilih game dan tidak mengubah urutan. Bila Gemini tidak tersedia, kartu rekomendasi tetap tampil dengan ringkasan templat.

Rancangan visual (alur, simulator, cold start) ada di [`docs/`](docs/), terutama [`alur-aplikasi-end-to-end.html`](docs/alur-aplikasi-end-to-end.html). Buka langsung di browser.

---

## Struktur Folder

```text
steam-recommender/
├── app.py                           # Beranda Streamlit: pilih user -> rekomendasi -> ringkasan -> tanya jawab
├── pages/                           # Halaman breakdown: Recommender, Sentimen DL, GenAI & RAG, Cold Start
├── src/steam_ai/                    # Kode aplikasi (dipakai notebook, skrip, dan Streamlit)
│   ├── data.py  recommender.py      #   data + hybrid recommender + routing + cold start
│   ├── sentiment.py  rerank.py      #   skor sentimen DL + re-ranking
│   ├── rag.py  genai.py             #   konteks RAG, klien Gemini, prompt, validasi, cache, fallback
│   ├── pipeline.py  ui.py  paths.py #   orkestrasi ask(), pembantu tampilan, lokasi folder
├── .streamlit/config.toml           # Tema dan opsi server Streamlit
├── pyproject.toml                   # Paket steam_ai (pip install -e .) dan konfigurasi pytest
├── scripts/                         # Pembangun artefak dan alat bantu (lihat "Urutan menjalankan")
├── tests/                           # Uji otomatis (semuanya offline)
├── notebooks/                       # Eksplorasi & pelatihan (sumber kebenaran angka)
│   ├── Recommender_System2.ipynb    #   EDA, metode, evaluasi, hybrid (versi rapi)
│   ├── DL_Sentiment_Pipeline.ipynb  #   pelatihan model sentimen -> artifacts/
│   └── GenAI_RAG_Pipeline.ipynb     #   indeks RAG, re-ranking, uji Gemini -> artifacts/
├── docs/                            # Dokumen alur (HTML)
├── dataset/                         # Data mentah (di-ignore Git)
├── artifacts/                       # Hasil build: model, indeks, laporan, cache (di-ignore Git)
├── .env                             # GEMINI_API_KEY (di-ignore Git; salin dari .env.example)
└── requirements.txt
```

`dataset/`, `artifacts/`, dan `.env` tidak masuk Git. Artefak dibuat ulang lewat langkah di bawah.

---

## Dataset

| Berkas | Sumber | Dipakai oleh |
|---|---|---|
| `steam.csv`, `steam_description_data.csv`, `steam_requirements_data.csv`, `steam_media_data.csv`, `steamspy_tag_data.csv`, … | [Steam Store Games (`nikdavis/steam-store-games`)](https://www.kaggle.com/datasets/nikdavis/steam-store-games) | Recommender, RAG |
| `steam-200k.csv` (perilaku `play`/`purchase` + jam main) | [Steam Video Games (`tamber/steam-video-games`)](https://www.kaggle.com/datasets/tamber/steam-video-games) | Recommender |
| `steam_reviews_scraped.parquet` (ulasan teks, 346 game) | **Hasil scraping Steam Community, bukan dari Kaggle.** Letakkan manual di `dataset/` | Notebook DL Sentiment |

Tanpa `steam_reviews_scraped.parquet`, notebook DL tidak bisa dijalankan dan aplikasi tidak punya skor sentimen (`game_sentiment_summary.parquet`). Repo ini tidak menyertakan skrip scraping-nya.

---

## Setup

### 1. Virtual environment dan dependensi

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps      # memasang paket steam_ai (src/) agar bisa di-import dari mana saja
```
> Bila muncul error `ExecutionPolicy`, jalankan sekali: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, lalu aktifkan ulang `.venv`.

**Linux / macOS:**
```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && pip install -r requirements.txt && pip install -e . --no-deps
```

Diuji dengan Python 3.12 (TensorFlow ≥ 2.16 mendukung 3.12). `tensorflow` hanya dibutuhkan untuk menjalankan ulang notebook DL; aplikasi Streamlit memakai hasil yang sudah disimpan.

### 2. Dataset

- **Otomatis (Kaggle):** taruh `kaggle.json` (Kaggle → Settings → API) di root proyek, lalu jalankan sel unduh di notebook `Recommender_System2.ipynb`.
- **Manual:** letakkan CSV dari dua dataset Kaggle di atas, plus `steam_reviews_scraped.parquet`, ke folder `dataset/`.

### 3. Kunci Gemini (opsional)

```powershell
Copy-Item .env.example .env      # lalu isi GEMINI_API_KEY di .env
```
Tanpa kunci (atau bila masih berisi nilai contoh `your_gemini_api_key_here`), aplikasi tetap jalan: ringkasan memakai templat statis. Kunci tidak pernah dicetak atau disimpan di artefak.

---

## Urutan menjalankan

Jalankan **berurutan** dari root proyek (dengan `.venv` aktif). Setiap langkah menghasilkan artefak yang dibutuhkan langkah berikutnya.

| # | Langkah | Perintah | Menghasilkan (di `artifacts/`) | Dibutuhkan oleh |
|---|---|---|---|---|
| 1 | Latih model sentimen DL | Jalankan semua sel `notebooks/DL_Sentiment_Pipeline.ipynb` | `dl_sentiment_model.keras`, `game_sentiment_summary.parquet`, `dl_evaluation.json` | langkah 2, aplikasi (wajib) |
| 2 | Bangun indeks RAG | Jalankan semua sel `notebooks/GenAI_RAG_Pipeline.ipynb` (tanpa kunci pun bisa) | `rag_index.joblib` | aplikasi (wajib) |
| 3 | Bangun recommender | `python scripts/02_build_recommender.py` | `recommender.joblib` | aplikasi (wajib) |
| 4 | Evaluasi ambang jalur & cold start | `python scripts/03_eval_routes.py` | `route_eval.json` | halaman Cold Start dan Recommender |
| 5 | Ekspor tabel evaluasi notebook | `python scripts/05_export_report.py` | `recommender_report.json` | halaman Recommender |
| 6 | Jalankan aplikasi | `streamlit run app.py` | — | — |

Catatan:
- **Langkah 1** memakan sekitar 5–10 menit di CPU (±7 menit di mesin pengembangan). Di **Windows**, bila penyimpanan model gagal dengan `UnicodeEncodeError ... cp1252`, jalankan Jupyter/VS Code dengan `PYTHONUTF8=1` (Keras menulis berkas konfigurasi dengan encoding bawaan Windows). Contoh headless:
  ```powershell
  pip install nbconvert
  $env:PYTHONUTF8 = "1"
  cd notebooks
  python -m nbconvert --to notebook --execute --inplace DL_Sentiment_Pipeline.ipynb
  ```
- **Langkah 2** akan memakai Gemini bila kunci valid ada di `.env`; tanpa kunci, sel Gemini memakai mode lokal dan indeks RAG tetap terbentuk.
- **Langkah 5** membaca keluaran tersimpan di `Recommender_System2.ipynb`, jadi notebook itu pernah dijalankan (keluarannya sudah ikut tersimpan di repo).
- Halaman yang datanya belum ada menampilkan petunjuk perintah yang perlu dijalankan, bukan galat.
- Bila artefak (`recommender.joblib`, indeks RAG, atau skor sentimen) dibangun ulang, cache ringkasan Gemini otomatis tidak terpakai.

---

## Menjalankan aplikasi

```powershell
streamlit run app.py
```

Browser terbuka otomatis; bila tidak, buka `http://localhost:8501`. Beberapa catatan:
- Jalankan dari root proyek dengan `.venv` aktif, dan pastikan artefak langkah 1-5 di atas sudah ada.
- Tema (warna Steam) diatur di `.streamlit/config.toml`, sisanya di `src/steam_ai/ui.py`.
- Streamlit tidak selalu memuat ulang modul di `src/steam_ai/` saat file berubah. Setelah mengubah kode di sana, hentikan server (`Ctrl+C`) lalu jalankan lagi.
- Ganti port dengan `streamlit run app.py --server.port 8600`.

| Halaman | Isi |
|---|---|
| **Beranda** | Pilih user dari data (atau ketik User ID), atau **Mulai baru** dengan memilih tag/game favorit. Hasil: jalur yang dipakai, ringkasan GenAI (paragraf, tema, dan tiga sorotan: paling cocok / paling ringan / perlu hati-hati), 10 kartu game (banner, harga, status risiko, sentimen, perubahan peringkat, alasan, detail spek dan kutipan ulasan), lalu **Tanya Jawab** di bagian bawah: tanya bebas soal game, cakupan *Rekomendasi ini* (10 kartu) atau *Seluruh katalog* (dicari lewat RAG; kueri Indonesia diperluas ke istilah Inggris, hasil diurutkan dengan bobot popularitas). Jawaban Gemini hanya dari data yang dikirim, JSON divalidasi, appid karangan ditolak, bila data tak ada wajib menjawab *tidak tersedia*; tanpa kunci Gemini tampil data game saja. Tiap pertanyaan berdiri sendiri (tanpa memori percakapan); percakapan dikosongkan saat rekomendasi baru dibuat |
| **Recommender** | Cara kerja hybrid, perbandingan metode (NDCG/Precision/Recall/HitRate dengan selang kepercayaan), perbaikan bertahap, evaluasi menurut jumlah game, coba sendiri |
| **Sentimen DL** | Data, perbandingan model, distribusi status risiko 346 game, penjelajah per game |
| **GenAI & RAG** | Kontrak dan pengaman, contoh prompt, pencarian RAG, status Gemini |
| **Cold Start** | Tangga fallback, hasil evaluasi, demo interaktif |

**Tiga jalur rekomendasi** (dipilih otomatis dari jumlah game user):

| Jumlah game | Jalur | Skor |
|---|---|---|
| 0 | Cold start | populer × (0,1 + porsi tag pilihan yang cocok); bila ada game favorit, separuhnya dari hybrid game favorit; tanpa pilihan = populer |
| 1–2 | Light | Popularitas 0,2 · Content 0,2 · User-CF 0,6 |
| ≥ 3 | Hybrid | Popularitas 0,2 · Content 0,2 · User-CF 0,2 · Item-CF 0,4 (bobot hasil tuning notebook) |

"Teman" di dataset tidak ada. Sebagai gantinya aplikasi menampilkan **pemain serupa** (tetangga collaborative filtering).

---

## Pengujian

Semua uji berjalan **offline** (klien Gemini palsu, GenAI dimatikan di uji aplikasi) dan tidak memakai kuota API.

```powershell
pytest                                   # semua uji sekaligus
pytest tests/test_qa.py                  # satu berkas saja
python tests/test_qa.py                  # atau jalankan berkas langsung (cetak rincian tiap uji)
```

| Berkas | Yang diuji |
|---|---|
| `tests/test_recommender_vs_notebook.py` | hasil recommender sama dengan notebook; routing; cold start |
| `tests/test_rerank_vs_notebook.py` | rumus re-ranking sama dengan notebook; perilaku pada data nyata |
| `tests/test_genai_pipeline.py` | pengaman GenAI: JSON, appid asing, cache, fallback, privasi (28 uji) |
| `tests/test_qa.py` | Tanya Jawab: perluasan kueri, pencarian, validasi, cakupan, pengaman (22 uji) |
| `tests/test_app.py` | semua halaman Streamlit + alur Beranda (headless, cache sementara) |

---

## Keputusan terbuka dan keterbatasan

- **Bobot jalur hybrid (≥ 3 game)** masih bobot notebook. Di simulasi riwayat kecil, bobot Pop 0,2 · User-CF 0,6 · Item-CF 0,2 unggul signifikan, tetapi protokol evaluasinya berbeda dari notebook. Perlu diuji ulang di notebook sebelum diganti.
- **Model DL bukan yang terbaik secara keseluruhan:** pembanding non-DL (TF-IDF + Logistic Regression) mencatat Macro-F1 dan ROC-AUC lebih tinggi pada data test. Hasil lengkap ada di halaman Sentimen DL.
- **Cakupan sentimen:** hanya 346 game yang punya skor DL (sekitar 94% game di top-10 rekomendasi). Game lain memakai rasio ulasan historis dan ditandai *Hanya data historis*.
- **Cold start dari tag:** keunggulan atas "populer saja" modest (NDCG ≈ +0,03), dan evaluasinya memakai tag yang disimulasikan dari game user sendiri (batas atas optimistis).
- **Gemini** dipanggil lewat Interactions API dengan urutan model cadangan (lihat `src/steam_ai/genai.py`). Nama model dan revisi API mengikuti notebook; ubah di sana bila layanan berubah.

---

## Google Colab

Notebook (bukan aplikasi Streamlit) dapat dijalankan di Colab: unggah `requirements.txt`, jalankan `!pip install -r requirements.txt` di sel paling atas, dan pastikan folder `dataset/` (atau `kaggle.json`) tersedia sesuai path di notebook. Untuk membuat artefak aplikasi, unduh `artifacts/` hasilnya ke mesin lokal lalu lanjutkan dari langkah 3.
