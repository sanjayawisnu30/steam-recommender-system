"""Halaman Recommender: cara kerja hybrid, perbandingan metode, evaluasi per jumlah game, dan coba sendiri."""
import pandas as pd
import streamlit as st

from steam_ai.ui import sekat, inject_css, line_multi, bar_h, load_json, load_pipeline, need

st.set_page_config(page_title="Recommender · Steam", page_icon=":material/sports_esports:", layout="wide")
inject_css()
p = load_pipeline()
rep = need(load_json("recommender_report.json"), "python scripts/05_export_report.py")
route = load_json("route_eval.json")

st.title("Recommender")
st.markdown("Masukkan User ID untuk melihat daftar mentah dari recommender. Di bawahnya ada penjelasan cara kerja dan hasil evaluasinya.")

# ------------------------------------------------------------------------------ coba sendiri
st.header("Coba sendiri")
uid_txt = st.text_input("User ID", value="151603712", help="Contoh: 151603712 (riwayat banyak), 144736 (1 game)")
if uid_txt.strip().isdigit() and p.rec.has_user(int(uid_txt)):
    uid = int(uid_txt)
    jalur = p.rec.route(p.rec.n_played(uid))
    st.markdown(f"**{p.rec.n_played(uid)} game** · jalur **{jalur}** · sering dimainkan: {', '.join(p.rec.played_games(uid, 5))}")
    r = p.rec.recommend(uid, 10)
    st.dataframe(r.rename(columns={"name": "Game", "genres": "Genre", "price": "Harga", "ml_score": "Skor ML",
                                   "dorongan_utama": "Dorongan utama"}).drop(columns="appid"), hide_index=True, width="stretch")
    st.caption("Ini daftar mentah dari recommender, sebelum diurutkan ulang dengan sentimen (lihat Beranda untuk hasil akhir).")
else:
    st.warning("User ID tidak ditemukan.")

sekat("Cara kerja dan evaluasi")

st.header("Komponen skor hybrid")
st.markdown("Skor hybrid menggabungkan empat komponen, "
            "masing-masing dinormalisasi ke skala 0–1.")
st.table(pd.DataFrame({
    "Komponen": ["Popularitas", "Content-based", "User-based CF", "Item-based CF"],
    "Ide": ["jumlah pemain game itu", "kemiripan genre/tag/kategori dengan game utama user",
            "game yang dimainkan pemain bergaya serupa (1.000 tetangga terdekat)", "game yang sering dimainkan bersama game user"],
    "Bobot hybrid": [f"{v:.1f}" for v in rep["bobot_hybrid"].values()],
    "Bobot jalur light": ["0,2", "0,2", "0,6", "0"],
}).set_index("Komponen"))
st.caption("Jalur dipilih dari jumlah game: 0 = cold start, 1–2 = light, ≥ 3 = hybrid penuh. "
           "Bobot hybrid hasil tuning notebook; bobot light hasil evaluasi di bagian bawah.")

# ------------------------------------------------------------------------------ perbandingan metode
st.header("Perbandingan metode pada data test")
K = st.radio("Panjang daftar (K)", ["10", "5"], horizontal=True)
df = pd.DataFrame(rep["final_test"][K])
st.altair_chart(bar_h(df, "model", "ndcg", err="ndcg_ci", highlight=["Hybrid baru (4 komponen)"],
                      title=f"NDCG@{K}, {rep['n_user_test']:,} user test (garis = selang kepercayaan 95%)", x_title=f"NDCG@{K}"),
                width="stretch")
tabel = pd.DataFrame({
    "Model": df["model"],
    f"Precision@{K}": df.apply(lambda r: f"{r.precision:.3f} ± {r.precision_ci:.3f}", axis=1),
    f"Recall@{K}": df.apply(lambda r: f"{r.recall:.3f} ± {r.recall_ci:.3f}", axis=1),
    f"HitRate@{K}": df.apply(lambda r: f"{r.hitrate:.3f} ± {r.hitrate_ci:.3f}", axis=1),
    f"NDCG@{K}": df.apply(lambda r: f"{r.ndcg:.3f} ± {r.ndcg_ci:.3f}", axis=1),
    "Coverage": df["coverage_pct"].map(lambda v: f"{v:.1f}%"),
})
st.dataframe(tabel, hide_index=True, width="stretch")
st.info("Popularitas saja sudah cukup akurat, tetapi coverage-nya hanya sekitar 1%: hampir semua user menerima daftar yang sama. "
        "Hybrid baru lebih akurat dan lebih beragam (coverage sekitar 34%). Content-based murni lemah karena genre dan tag "
        "antar game di data ini terlalu mirip.")

st.subheader("Perbaikan hybrid bertahap (data validation)")
steps = pd.DataFrame(rep["langkah_hybrid_validation"])
st.altair_chart(bar_h(steps, "model", "ndcg", err="ndcg_ci", highlight=["H5. Hybrid baru (4 komponen)"],
                      title="NDCG@10 tiap langkah perbaikan", x_title="NDCG@10"), width="stretch")

# ------------------------------------------------------------------------------ per jumlah game
st.header("User dengan riwayat sedikit")
if route is None:
    st.info("Data belum tersedia. Jalankan: `python scripts/03_eval_routes.py`")
else:
    A = route["A_jalur_per_jumlah_game"]
    pool_l = A["bobot_light_m1_m2"]["uji_test"]
    pool_h = A["bobot_hybrid_m3_m10"]["uji_test"]
    rows = []
    for m in ["1", "2", "3", "5", "10"]:
        terpilih = (pool_l if m in pool_l else pool_h)[m]["ndcg_bobot_gabungan"]
        for nama, v in (("Populer saja", A[m]["ndcg_populer"]), ("Content-based saja", A[m]["ndcg_content"]),
                        ("Hybrid (bobot notebook)", A[m]["ndcg_hybrid_kini"]), ("Bobot terpilih di validation", terpilih)):
            rows.append({"Game yang diketahui": int(m), "Metode": nama, "NDCG@10": v})
    d = pd.DataFrame(rows)
    order = ["Populer saja", "Content-based saja", "Hybrid (bobot notebook)", "Bobot terpilih di validation"]
    st.altair_chart(line_multi(d, "Game yang diketahui", "NDCG@10", "Metode", order,
                               title="NDCG@10 menurut jumlah game yang diketahui (simulasi)", x_title="jumlah game yang diketahui"),
                    width="stretch")
    st.dataframe(d.pivot(index="Game yang diketahui", columns="Metode", values="NDCG@10")[order].round(3), width="stretch")
    st.caption("Riwayat disimulasikan: dari user yang punya banyak game, hanya *m* game yang dianggap diketahui dan sisanya "
               "disembunyikan (matriks latih dibangun tanpa game tersembunyi). Untuk 1–2 game, “bobot terpilih” = bobot jalur light "
               "(dipakai aplikasi). Untuk ≥ 3 game itu bobot alternatif yang **belum dipakai** karena berbeda dari tuning notebook; "
               "protokol evaluasinya berbeda, jadi ini keputusan yang masih terbuka.")
