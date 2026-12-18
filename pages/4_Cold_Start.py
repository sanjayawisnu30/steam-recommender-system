"""Halaman Cold Start: tangga fallback, hasil evaluasi, dan demo interaktif."""
import numpy as np
import pandas as pd
import streamlit as st

from steam_ai.ui import sekat, inject_css, bar_h, load_json, load_pipeline, need

st.set_page_config(page_title="Cold Start · Steam", page_icon=":material/sports_esports:", layout="wide")
inject_css()
p = load_pipeline()
route = need(load_json("route_eval.json"), "python scripts/03_eval_routes.py")

st.title("Cold Start")
st.markdown("Pilih tag dan game favorit untuk melihat rekomendasi bagi user tanpa riwayat. Di bawahnya ada penjelasan tangga fallback dan evaluasinya.")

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

sekat("Cara kerja dan evaluasi")

st.header("Tangga fallback")
st.markdown("Collaborative filtering butuh riwayat. Bila riwayat user kurang, aplikasi turun ke metode berikutnya yang datanya tersedia "
            "dan menampilkan dasar rekomendasinya di layar.")
for no, judul, isi, warna in [
    ("1", "Riwayat cukup (≥ 3 game) → Hybrid penuh", "CF + content-based + popularitas. “Berdasarkan game yang kamu mainkan dan pemain bergaya serupa.”", "#a4d007"),
    ("2", "Riwayat 1–2 game → Jalur light", "User-CF dominan + popularitas (bobot 0,6 / 0,2 / 0,2). Content-based tidak dijadikan penentu karena paling lemah.", "#66c0f4"),
    ("3", "Tanpa riwayat, ada pilihan → Onboarding", "Skor = popularitas × (0,1 + porsi tag pilihan yang cocok). Bila ada game favorit, separuh skor dari hybrid game favorit.", "#f2c744"),
    ("4", "Tanpa riwayat, tanpa pilihan → Populer", "Game populer yang tetap melewati pemeriksaan sentimen ulasan.", "#8f98a0")]:
    st.markdown(f'<div style="background:#16202d;border-left:3px solid {warna};padding:10px 16px;margin-bottom:8px"><b>{no}. {judul}</b><br>'
                f'<span class="muted">{isi}</span></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------ evaluasi B
st.header("Pilihan tag dibanding populer saja")
B = route["B_cold_start_preferensi"]
rows = []
for cw in np.round(np.arange(0, 1.01, 0.1), 1):
    nm = "Populer saja (tag 0%)" if cw == 0 else ("Tag saja (100%)" if cw == 1 else f"Campuran, bobot tag {int(cw * 100)}%")
    rows.append({"Skor": nm, "NDCG@10": B[f"cosine_cw_{cw:.1f}"][0]})
rows.append({"Skor": "Populer × porsi tag cocok (dipakai)", "NDCG@10": B["eksak_x_populer_a_0.1"][0]})
d = pd.DataFrame(rows)
st.altair_chart(bar_h(d, "Skor", "NDCG@10", highlight=["Populer × porsi tag cocok (dipakai)"],
                      title="NDCG@10, 3 tag pilihan (simulasi, 2.069 user dengan ≥ 5 game)", x_title="NDCG@10"), width="stretch")
st.warning("Bobot tag yang besar justru jauh lebih buruk daripada populer saja (tag 70%: 0,07 vs 0,37). "
           "Bentuk perkalian terbaik (0,40), tetapi hanya unggul sekitar 0,03 dari populer saja. "
           "Tag disimulasikan dari game milik user sendiri, jadi angka ini cenderung terlalu optimistis.")

# ------------------------------------------------------------------------------ evaluasi A
st.header("Ambang jalur: hasil evaluasi")
A = route["A_jalur_per_jumlah_game"]
tab = pd.DataFrame([{"Game diketahui": int(m), "Populer": A[m]["ndcg_populer"], "Content-based": A[m]["ndcg_content"],
                     "Hybrid notebook": A[m]["ndcg_hybrid_kini"], "Jumlah user uji": A[m]["n_user_test"]} for m in ["1", "2", "3", "5", "10"]])
st.dataframe(tab, hide_index=True, width="stretch")
st.caption("NDCG@10. Pada 1–2 game, hybrid berbobot notebook kalah dari popularitas saja, sedangkan bobot jalur light menang signifikan. "
           "Rincian grafik ada di halaman Recommender.")
