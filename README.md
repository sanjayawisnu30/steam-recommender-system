# Steam Game Recommender System

Project sistem rekomendasi game Steam menggunakan pendekatan **Content-Based Filtering**, **Collaborative Filtering**, dan **Hybrid Recommender** berdasarkan metadata game Steam Store serta riwayat interaksi/jam bermain user.

> **Status Project:** Saat ini project masih berupa notebook eksplorasi di [`notebooks/Recommender_System.ipynb`](notebooks/Recommender_System.ipynb).

---

## Struktur Folder

```text
steam-recommender/
├── dataset/                         # Data mentah Kaggle (di-ignore Git)
├── notebooks/
│   └── Recommender_System.ipynb     # Notebook utama (EDA, modeling, evaluasi, rekomendasi)
├── .gitignore
├── kaggle.json                      # Kredensial Kaggle API (opsional, di-ignore Git)
└── requirements.txt                 # Dependensi Python (untuk .venv lokal & Google Colab)
```

---

## Dataset

Notebook ini menggabungkan dua dataset dari Kaggle:
1. **[Steam Store Games (`nikdavis/steam-store-games`)](https://www.kaggle.com/datasets/nikdavis/steam-store-games)** — Metadata game (`steam.csv`, tag SteamSpy, deskripsi, dll.).
2. **[Steam Video Games (`tamber/steam-video-games`)](https://www.kaggle.com/datasets/tamber/steam-video-games)** — Data perilaku user (`purchase` / `play` dan `hours_played` pada `steam-200k.csv`).

---

## Cara Setup & Running Lokal (dengan `.venv`)

### 1. Buat dan Aktifkan Virtual Environment

Buka terminal di root folder project (`steam-recommender/`), lalu jalankan:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> Jika muncul error `ExecutionPolicy` di PowerShell, jalankan perintah ini sekali lalu aktifkan ulang `.venv`:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**Windows (CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependensi

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Siapkan Dataset

- **Opsi A — Download otomatis lewat notebook:**
  1. Unduh file `kaggle.json` dari halaman **Settings → API** di akun Kaggle Anda.
  2. Letakkan `kaggle.json` di root folder project (`steam-recommender/kaggle.json`).
  3. Jalankan cell download Kaggle di bagian awal notebook; dataset otomatis diunduh dan diekstrak ke folder `dataset/`.

- **Opsi B — Manual:**
  Jika file CSV dari kedua dataset di atas sudah diletakkan di dalam folder `dataset/` (`steam.csv`, `steam-200k.csv`, `steam_description_data.csv`, dll.), Anda dapat **melewati cell download & ekstrak Kaggle** dan langsung menjalankan cell pemuatan CSV ke bawah.

### 4. Jalankan Notebook

**Via VS Code / Editor IDE:**
1. *(Opsional)* Daftarkan `.venv` sebagai kernel Jupyter:
   ```bash
   python -m ipykernel install --user --name=steam-recommender --display-name="Python (.venv steam-recommender)"
   ```
2. Buka [`notebooks/Recommender_System.ipynb`](notebooks/Recommender_System.ipynb).
3. Klik **Select Kernel** di pojok kanan atas → pilih `.venv` (`Python 3.12` / `Python (.venv steam-recommender)`).
4. Jalankan cell satu per satu atau klik **Run All**.

**Via Browser (JupyterLab):**
```bash
pip install jupyterlab
jupyter lab notebooks/Recommender_System.ipynb
```

---

## Cara Running di Google Colab

1. Buka [`notebooks/Recommender_System.ipynb`](notebooks/Recommender_System.ipynb) di Google Colab.
2. Upload [`requirements.txt`](requirements.txt) lalu install dependensi di cell paling atas:
   ```python
   !pip install -r requirements.txt
   ```
3. Pastikan file `kaggle.json` atau dataset sudah tersedia sesuai path yang digunakan di notebook sebelum menjalankan cell load data.

---

## Ringkasan Alur di Notebook

1. **Import & Dataset Import:** Setup path (`dataset/` dan `kaggle.json`), unduh/ekstrak dataset Kaggle.
2. **Data Exploration (EDA):** Analisis perilaku user (`purchase` vs `play`, distribusi jam main, sparsity, popularitas), profil katalog `steam.csv`, serta analisis coverage hasil merge.
3. **Content-Based Filtering:** Penggabungan fitur teks, `CountVectorizer`, `Cosine Similarity`, dan `NearestNeighbors` (KNN).
4. **Collaborative Filtering:** Pendekatan berbasis genre, tag SteamSpy, dan user-based / item-based menggunakan `hours_played` log + `TruncatedSVD`.
5. **Hybrid & Evaluasi:** Split train/test, tuning bobot komponen hybrid (`popularity`, `content-based`, `user-based CF`, `item-based CF`), dan evaluasi metrik ranking pada data test.
6. **Inferensi Rekomendasi:** Fungsi `recommend(user_id, top_n=10)` untuk user yang sudah ada dan `recommend_from_games(game_names, top_n=10)` untuk user baru (*cold start*).
