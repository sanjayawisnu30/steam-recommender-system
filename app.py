"""Beranda: pilih user (atau mulai baru) -> rekomendasi game + ringkasan GenAI.

Jalankan:  streamlit run app.py
"""
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import streamlit as st

from steam_ai.ui import JALUR, SUMBER, inject_css, load_pipeline, render_card

st.set_page_config(page_title="Steam Game Recommender", page_icon="🎮", layout="wide")
inject_css()
p = load_pipeline()

DEMO_USERS = (151603712, 144736)   # contoh dari notebook Recommender (riwayat banyak / 1 game)


@st.cache_data(show_spinner=False)
def contoh_user(_rec) -> dict:
    """Contoh user per kelompok riwayat (acak tetap), untuk dropdown."""
    n = np.diff(_rec.R.indptr)
    rng = np.random.default_rng(7)
    grup = {"Riwayat banyak (≥ 10 game)": n >= 10, "Riwayat sedang (3–9 game)": (n >= 3) & (n < 10),
            "Riwayat sangat sedikit (1–2 game)": (n >= 1) & (n < 3)}
    out = {}
    for nama, mask in grup.items():
        idx = np.flatnonzero(mask)
        pick = list(rng.choice(idx, min(8, len(idx)), replace=False))
        demo = [i for i in (int(np.searchsorted(_rec.user_ids, u)) for u in DEMO_USERS) if mask[i] and i not in pick]
        out[nama] = [(int(_rec.user_ids[i]), int(n[i]), _rec.played_games(int(_rec.user_ids[i]), 1)[0]) for i in demo + pick]
    return out


@st.cache_data(show_spinner=False)
def daftar_game(_rec) -> list[str]:
    order = np.argsort(-_rec.pop, kind="stable")
    return [str(_rec.items_df["name"].iloc[i]) for i in order]


# ---------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan")
    mode = st.radio("Siapa penggunanya?", ["Pilih user dari data", "Mulai baru (cold start)"])
    ada_llm = p.client is not None and p.client.available
    use_llm = st.toggle("Ringkasan GenAI (Gemini)", value=ada_llm, disabled=not ada_llm)
    if ada_llm:
        st.caption("Kunci Gemini terisi. Hasil di-cache, jadi user yang sama tidak memanggil API lagi.")
    else:
        st.caption("Kunci Gemini belum diisi di `.env`: ringkasan memakai templat statis. Kartu rekomendasi tetap lengkap.")
    st.divider()
    st.caption("Halaman lain (menu di atas) menjelaskan tiap komponen: Recommender, Sentimen DL, GenAI & RAG, Cold Start.")

# ---------------------------------------------------------------------------------------- input
st.title("🎮 Steam Game Recommender")
st.caption("Rekomendasi dari recommender hybrid, diurutkan ulang dengan sentimen ulasan (DL), lalu dijelaskan oleh GenAI.")

user_id, tags, favorit = None, [], []
if mode == "Pilih user dari data":
    contoh = contoh_user(p.rec)
    c1, c2, c3 = st.columns([2, 3, 2])
    grup = c1.selectbox("Tipe riwayat", list(contoh))
    pilihan = c2.selectbox("Contoh user", contoh[grup], format_func=lambda t: f"{t[0]} · {t[1]} game · mis. {t[2]}")
    ketik = c3.text_input("…atau ketik User ID", placeholder="mis. 151603712")
    user_id = pilihan[0]
    if ketik.strip():
        if ketik.strip().isdigit() and p.rec.has_user(int(ketik.strip())):
            user_id = int(ketik.strip())
        else:
            st.error("User ID tidak ditemukan di data. Pakai contoh user di sebelah kiri atau periksa angkanya.")
            st.stop()
else:
    c1, c2 = st.columns(2)
    tags = c1.multiselect("Genre / tag yang kamu suka", p.rec.available_tags(40), help="Pilih beberapa. Boleh dikosongkan.")
    favorit = c2.multiselect("Game favorit (opsional, maks. 3)", daftar_game(p.rec), max_selections=3)
    if not tags and not favorit:
        st.info("Tanpa pilihan apa pun, yang ditampilkan adalah game populer yang lolos pemeriksaan ulasan.")

if st.button("Tampilkan rekomendasi", type="primary"):
    with st.spinner("Menyusun rekomendasi…"):
        st.session_state["hasil"] = p.ask(user_id=user_id, tags=tags, favorit=favorit, use_llm=use_llm)

# ---------------------------------------------------------------------------------------- hasil
h = st.session_state.get("hasil")
if h:
    st.divider()
    st.subheader("Rekomendasi untukmu")
    st.markdown(f"**Jalur:** {JALUR.get(h['jalur'], h['jalur'])} &nbsp;·&nbsp; **Dasar:** {h['basis']}")
    for w in h["peringatan"]:
        st.warning(f"Diabaikan: {w}")

    if h["user"]:
        u = h["user"]
        with st.expander(f"Profil user {u['user_id']} · {u['n_game']} game", expanded=False):
            st.markdown("**Sering dimainkan:** " + ", ".join(u["riwayat"]))
            if u["pemain_serupa"]:
                st.markdown("**Pemain dengan selera mirip** (tetangga collaborative filtering):")
                st.dataframe([{"Kemiripan": r["kemiripan"], "Jumlah game": r["jumlah_game"], "Game yang sama": r["game_sama"],
                               "Game baru untukmu": r["game_baru_untukmu"]} for r in u["pemain_serupa"]], hide_index=True)

    st.markdown(f'<div class="sumbox"><b>Ringkasan</b><br>{html.escape(h["ringkasan"])}</div>', unsafe_allow_html=True)
    st.caption(SUMBER.get(h["sumber_ringkasan"], "") + (f" · model {h['model']}" if h["model"] else "") + f" · {h['detik']} dtk")
    if h["catatan_data"]:
        st.caption("Catatan data: " + h["catatan_data"])

    for k in h["kartu"]:
        render_card(k)
