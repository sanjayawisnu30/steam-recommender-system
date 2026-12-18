"""Halaman Tanya Jawab: tanya soal game; dijawab hanya dari data (rekomendasi user atau pencarian RAG di katalog)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st

from steam_ai.ui import SUMBER, inject_css, load_pipeline

st.set_page_config(page_title="Tanya Jawab · Steam", page_icon="❓", layout="wide")
inject_css()
p = load_pipeline()

st.title("❓ Tanya Jawab")
st.markdown("Tanya apa saja tentang game. Jawaban **hanya** berasal dari data yang ditemukan (deskripsi, spesifikasi PC, sentimen, kutipan ulasan). "
            "Bila datanya tidak ada, AI wajib menjawab *tidak tersedia*. Tiap pertanyaan dijawab sendiri-sendiri (tanpa ingatan percakapan).")

hasil = st.session_state.get("hasil")
ada_llm = p.client is not None and p.client.available
c1, c2 = st.columns([3, 2])
cakupan = c1.radio("Cakupan data", ["Rekomendasi saya", "Seluruh katalog"], horizontal=True,
                   help="Rekomendasi saya: hanya 10 game dari Beranda. Seluruh katalog: 3.500 game, dicari lewat RAG.")
use_llm = c2.toggle("Jawaban GenAI (Gemini)", value=ada_llm, disabled=not ada_llm)
if not ada_llm:
    st.caption("Kunci Gemini belum diisi di `.env`: yang ditampilkan hanya data game yang paling relevan, tanpa teks AI.")

rekom_mode = cakupan == "Rekomendasi saya"
if rekom_mode and not hasil:
    st.info("Belum ada rekomendasi. Buka **Beranda** dan tekan *Tampilkan rekomendasi*, atau pilih cakupan *Seluruh katalog*.")
if rekom_mode and hasil:
    st.caption("Game yang bisa dibahas: " + ", ".join(k["name"] for k in hasil["kartu"]))

CONTOH = {
    True: ["Dari rekomendasi ini, mana yang paling ringan untuk laptop RAM 4-8GB tanpa kartu grafis mahal?",
           "Game mana yang berisiko dan apa keluhan pemainnya?",
           "Bandingkan kelebihan dan kekurangan dua game teratas.",
           "Berapa FPS persisnya kalau main game teratas di GPU RTX 5090?"],
    False: ["Game kooperatif teka-teki yang lucu", "Game horor yang bisa dimainkan sendiri",
            "Game bertahan hidup bareng teman, apa spesifikasi PC-nya?", "Berapa harga game racing paling populer di toko lain?"],
}
st.caption("Contoh pertanyaan (yang terakhir sengaja memancing jawaban *tidak tersedia*):")
cols = st.columns(4)
pending = None
for col, q in zip(cols, CONTOH[rekom_mode]):
    if col.button(q, key=f"ex_{rekom_mode}_{q[:20]}", width="stretch"):
        pending = q

if "chat" not in st.session_state:
    st.session_state["chat"] = []


def tampil(item: dict) -> None:
    with st.chat_message("user"):
        st.write(item["q"])
    with st.chat_message("assistant"):
        r = item["r"]
        st.write(r["jawaban"])
        if r["info_tidak_tersedia"]:
            st.caption("Tidak tersedia di data: " + r["info_tidak_tersedia"])
        if r["nama_dirujuk"]:
            st.markdown("Game yang dibahas: " + ", ".join(f"**{n}**" for n in r["nama_dirujuk"]))
        cap = SUMBER.get(r["sumber"], r["sumber"]).replace("ringkasan", "jawaban").replace("Ringkasan", "Jawaban")
        cap += (f" · model {r['model']}" if r["model"] else "") + f" · cakupan {r['cakupan']}"
        if r["kata_kunci"]:
            cap += f" · kata kunci pencarian: “{r['kata_kunci']}”"
        st.caption(cap + f" · {r['detik']} dtk")
        with st.expander("Game yang datanya dikirim ke AI"):
            st.write(", ".join(g["name"] for g in r["game_konteks"]) or "(tidak ada)")


for item in st.session_state["chat"]:
    tampil(item)

q = st.chat_input("Tulis pertanyaanmu…", disabled=rekom_mode and not hasil) or pending
if q:
    if rekom_mode:
        riwayat = (hasil["user"] or {}).get("riwayat") if hasil else None
        profil = ("game yang sering dimainkan: " + ", ".join(riwayat)) if riwayat else None
        with st.spinner("Mencari jawaban…"):
            r = p.ask_question(q, kartu=hasil["kartu"], use_llm=use_llm, profil=profil)
    else:
        with st.spinner("Mencari di katalog…"):
            r = p.ask_question(q, kartu=None, use_llm=use_llm)
    item = {"q": q, "r": r}
    st.session_state["chat"].append(item)
    tampil(item)

if st.session_state["chat"] and st.button("Hapus percakapan"):
    st.session_state["chat"] = []
    st.rerun()
