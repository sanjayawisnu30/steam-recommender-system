"""Halaman Cold Start: tangga fallback, hasil evaluasi, dan demo interaktif."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from steam_ai.ui import inject_css, bar_h, load_json, load_pipeline, need

st.set_page_config(page_title="Cold Start · Steam", page_icon="🧊", layout="wide")
inject_css()
p = load_pipeline()
route = need(load_json("route_eval.json"), "python scripts/03_eval_routes.py")

st.title("🧊 Cold Start")
st.markdown("Collaborative filtering butuh riwayat. Untuk user tanpa riwayat, aplikasi **turun tangga**: memakai metode terbaik yang datanya tersedia, "
            "dan jujur di layar tentang dasar rekomendasinya.")
for no, judul, isi, warna in [
    ("1", "Riwayat cukup (≥ 3 game) → Hybrid penuh", "CF + content-based + popularitas. “Berdasarkan game yang kamu mainkan dan pemain bergaya serupa.”", "#e6f6ea"),
    ("2", "Riwayat 1–2 game → Jalur light", "User-CF dominan + popularitas (bobot 0,6 / 0,2 / 0,2). Content-based tidak dijadikan penentu karena paling lemah.", "#eef4fc"),
    ("3", "Tanpa riwayat, ada pilihan → Onboarding", "Skor = popularitas × (0,1 + porsi tag pilihan yang cocok). Bila ada game favorit, separuh skor dari hybrid game favorit.", "#fff3d6"),
    ("4", "Tanpa riwayat, tanpa pilihan → Populer", "Game populer yang tetap melewati pemeriksaan sentimen ulasan.", "#eeeeee")]:
    st.markdown(f'<div style="background:{warna};border-radius:10px;padding:10px 16px;margin-bottom:8px"><b>{no}. {judul}</b><br>'
                f'<span class="muted">{isi}</span></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------ evaluasi B
st.header("Seberapa baik pilihan tag dibanding sekadar populer?")
B = route["B_cold_start_preferensi"]
rows = []
for cw in np.round(np.arange(0, 1.01, 0.1), 1):
    nm = "Populer saja (tag 0%)" if cw == 0 else ("Tag saja (100%)" if cw == 1 else f"Campuran, bobot tag {int(cw * 100)}%")
    rows.append({"Skor": nm, "NDCG@10": B[f"cosine_cw_{cw:.1f}"][0]})
rows.append({"Skor": "Populer × porsi tag cocok (dipakai)", "NDCG@10": B["eksak_x_populer_a_0.1"][0]})
d = pd.DataFrame(rows)
st.altair_chart(bar_h(d, "Skor", "NDCG@10", highlight=["Populer × porsi tag cocok (dipakai)"],
                      title="NDCG@10, 3 tag pilihan (simulasi, 2.069 user dengan ≥ 5 game)", x_title="NDCG@10"), width="stretch")
st.warning("Mencampur kecocokan tag dengan bobot besar justru **jauh lebih buruk** dari populer saja (tag 70% → 0,07 vs 0,37). "
           "Bentuk perkalian terbaik (0,40), tetapi keunggulannya atas populer saja modest (sekitar +0,03). "
           "Catatan: tag disimulasikan dari game milik user sendiri, sehingga ini batas atas yang optimistis.")

# ------------------------------------------------------------------------------ evaluasi A
st.header("Ambang jalur: hasil evaluasi")
A = route["A_jalur_per_jumlah_game"]
tab = pd.DataFrame([{"Game diketahui": int(m), "Populer": A[m]["ndcg_populer"], "Content-based": A[m]["ndcg_content"],
                     "Hybrid notebook": A[m]["ndcg_hybrid_kini"], "Jumlah user uji": A[m]["n_user_test"]} for m in ["1", "2", "3", "5", "10"]])
st.dataframe(tab, hide_index=True, width="stretch")
st.caption("NDCG@10. Pada 1–2 game, hybrid berbobot notebook kalah dari popularitas saja, sedangkan bobot jalur light menang signifikan. "
           "Rincian grafik ada di halaman Recommender.")

# ------------------------------------------------------------------------------ demo
st.header("Coba sendiri")
c1, c2 = st.columns(2)
tags = c1.multiselect("Genre / tag", p.rec.available_tags(40), default=["Co-op"])
fav = c2.multiselect("Game favorit (opsional)", [str(n) for n in p.rec.items_df["name"].iloc[np.argsort(-p.rec.pop)[:300]]], max_selections=3)
h = p.ask(tags=tags, favorit=fav, use_llm=False)
st.markdown(f"**Jalur:** {h['jalur']} · **Dasar:** {h['basis']}")
st.dataframe(pd.DataFrame([{"#": k["rank_after"], "Game": k["name"], "Sentimen": f"{k['dl_sentiment_score'] * 100:.0f}%",
                            "Status": k["refund_risk"], "Dorongan utama": k["dorongan_utama"]} for k in h["kartu"]]),
             hide_index=True, width="stretch")
