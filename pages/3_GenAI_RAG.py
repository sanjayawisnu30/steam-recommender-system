"""Halaman GenAI & RAG: bahan konteks, aturan prompt, contoh prompt, pencarian RAG, dan status Gemini."""
import pandas as pd
import streamlit as st

from steam_ai.genai import ATURAN, MODELS, PROMPT_VERSION, build_prompt
from steam_ai.paths import ART_DIR
from steam_ai.ui import sekat, inject_css, load_json, load_pipeline

st.set_page_config(page_title="GenAI & RAG · Steam", page_icon=":material/sports_esports:", layout="wide")
inject_css()
p = load_pipeline()

st.title("GenAI & RAG")
st.markdown("GenAI hanya menjelaskan daftar yang sudah final; ia tidak memilih game dan tidak mengubah urutan. "
            "Konteksnya disusun dari data lewat RAG, dan aturan prompt melarangnya menambah informasi di luar konteks itu.")

c = st.columns(3)
c[0].metric("Game di indeks RAG", f"{len(p.rag.docs):,}")
c[1].metric("Model (urutan cadangan)", MODELS[0], help=", ".join(MODELS))
ada = p.client is not None and p.client.available
c[2].metric("Status Gemini", "kunci terisi" if ada else "tanpa kunci")
n_cache = len(list((ART_DIR / "cache_genai").glob("*.json"))) if (ART_DIR / "cache_genai").exists() else 0
st.caption(f"Cache ringkasan: {n_cache} entri · versi prompt {PROMPT_VERSION}. Cache otomatis tidak terpakai bila artefak atau prompt berubah.")

# ------------------------------------------------------------------------------ contoh prompt
st.header("Contoh prompt untuk satu user")
uid = st.text_input("User ID", value="151603712")
if uid.strip().isdigit() and p.rec.has_user(int(uid)):
    h = p.ask(user_id=int(uid.strip()), use_llm=False)
    n = st.slider("Jumlah game dalam contoh", 1, 10, 3)
    profil = "game yang sering dimainkan: " + ", ".join(h["user"]["riwayat"])
    prompt = build_prompt(h["basis"], h["jalur"], h["kartu"][:n], profil)
    st.code(prompt, language="text")
    st.caption(f"{len(prompt):,} karakter untuk {n} game. Untuk 10 game sekitar 15 ribu karakter (± 4–5 ribu token). "
               "User ID tidak ikut dikirim.")
else:
    st.warning("User ID tidak ditemukan.")

# ------------------------------------------------------------------------------ pencarian RAG
st.header("Pencarian RAG (TF-IDF)")
st.markdown("Indeks yang sama dipakai untuk pertanyaan bebas. Gunakan bahasa Inggris, karena deskripsi game dari Steam berbahasa Inggris.")
q = st.text_input("Pertanyaan / kata kunci", value="cooperative puzzle game with humor and low RAM")
if q.strip():
    hit = p.rag.search(q, 8)
    st.dataframe(hit.rename(columns={"name": "Game", "genres": "Genre", "price": "Harga", "skor_rag": "Kecocokan"}).drop(columns="appid"),
                 hide_index=True, width="stretch")
    pilih = st.selectbox("Lihat konteks yang akan dikirim untuk game ini", hit["name"].tolist(), index=None)
    if pilih:
        aid = int(hit.loc[hit["name"] == pilih, "appid"].iloc[0])
        ctx = p.rag.context(aid)
        st.json(ctx, expanded=True)

sekat("Cara kerja")

st.header("Masukan, pengaman, keluaran")
a, b, d = st.columns(3)
with a:
    st.subheader("Masukan")
    st.markdown("- Top-10 game final + skor ML dan sentimen\n- Status risiko & jumlah ulasan\n- Maks. 2 kutipan positif + 2 negatif per game\n"
                "- Deskripsi singkat & spesifikasi PC\n- Profil user: nama game yang dimainkan / tag pilihan (tanpa User ID)\n- Dasar rekomendasi")
with b:
    st.subheader("Pengaman")
    st.markdown("- Jawab hanya dari DATA; tidak ada → “tidak tersedia”\n- Tidak boleh menambah/mengganti/mengurutkan ulang game\n"
                "- `appid` di luar daftar → ditolak, diulang sekali\n- JSON rusak / jaringan gagal → templat statis\n- Cache disk; kunci API tidak pernah dicetak")
with d:
    st.subheader("Keluaran (JSON)")
    st.code(
        '{\n'
        '  "ringkasan": "3-4 kalimat",\n'
        '  "tema": ["Co-op", "Sandbox"],\n'
        '  "sorotan": {\n'
        '    "paling_cocok": {"appid": 4000, "alasan": "..."},\n'
        '    "paling_ringan": {"appid": 620, "alasan": "..."},\n'
        '    "perlu_hati_hati": {"appid": 304050, "alasan": "..."}\n'
        '  },\n'
        '  "rekomendasi": [\n'
        '    {"appid": 4000, "alasan": "...", "catatan_risiko": ""}\n'
        '  ],\n'
        '  "catatan_data": ""\n'
        '}',
        language="json",
    )
with st.expander("Teks aturan lengkap yang dikirim ke model (system instruction)"):
    st.code(ATURAN, language="text")

# ------------------------------------------------------------------------------ sampel live
st.header("Contoh hasil live Gemini")
samples = load_json("genai_eval_samples.json") or []
live = [s for s in samples if s.get("live_gemini")]
if live:
    for s in live:
        with st.expander(f"{s['scenario']} · {s['model']}"):
            st.markdown(f"**Pertanyaan:** {s['question']}")
            st.write(s["answer"])
else:
    st.info("Belum ada contoh live tersimpan. Isi `GEMINI_API_KEY` di `.env`, jalankan ulang sel Gemini di "
            "`notebooks/GenAI_RAG_Pipeline.ipynb`, atau lihat ringkasan live langsung di Beranda.")
st.caption("Uji pengaman otomatis (tanpa jaringan): `pytest tests/test_genai_pipeline.py`.")
