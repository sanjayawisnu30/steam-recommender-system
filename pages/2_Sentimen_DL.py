"""Halaman Sentimen DL: data, perbandingan model, distribusi risiko, dan penjelajah per game."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import altair as alt
import pandas as pd
import streamlit as st

from steam_ai.ui import RISK, SERIES, inject_css, bar_h, load_json, load_pipeline, need, risk_badge, _style

st.set_page_config(page_title="Sentimen DL · Steam", page_icon="💬", layout="wide")
inject_css()
p = load_pipeline()
ev = need(load_json("dl_evaluation.json"), "jalankan notebooks/DL_Sentiment_Pipeline.ipynb")
summ = p.store.summary.reset_index()

st.title("💬 Sentimen DL")
st.markdown("Menjawab pertanyaan **“apakah game ini layak dan aman dibeli menurut ulasan terbaru?”**. Model membaca ulasan teks "
            "Steam, menghitung peluang ulasan positif per game, lalu memberi status risiko refund. Hasilnya dipakai untuk "
            "mengurutkan ulang rekomendasi.")

e = ev["eda"]
c = st.columns(4)
c[0].metric("Ulasan mentah → bersih", f"{e['raw_reviews']:,} → {e['clean_reviews']:,}")
c[1].metric("Game tercakup", e["unique_games_covered"])
c[2].metric("Ulasan positif", f"{e['positive_ratio'] * 100:.1f}%")
c[3].metric("Train / val / test", f"{e['train_size']:,} / {e['val_size']:,} / {e['test_size']:,}")

# ------------------------------------------------------------------------------ model
st.header("Perbandingan model (data test)")
tab = pd.DataFrame(ev["evaluation_table"])
tab["Model"] = tab["model"]
st.altair_chart(bar_h(tab, "Model", "macro_f1", highlight=[ev["selected_model"]],
                      title="Macro-F1 pada data test (oranye = model yang dipakai)", x_title="Macro-F1"), width="stretch")
st.dataframe(pd.DataFrame({
    "Model": tab["model"], "Jenis": tab["type"], "Accuracy": tab["accuracy"], "Macro-F1": tab["macro_f1"], "ROC-AUC": tab["roc_auc"],
    "Recall ulasan negatif": tab["neg_recall"], "Ambang": tab["threshold"], "Waktu / 100 ulasan (ms)": tab["latency_ms_100"],
}), hide_index=True, width="stretch")
st.warning("**Temuan jujur:** pembanding non-DL (TF-IDF + Logistic Regression) mencatat Macro-F1 dan ROC-AUC **lebih tinggi** dari semua "
           "model DL di data ini, dan ribuan kali lebih cepat. Model DL yang dipakai (Deep Residual NN) adalah yang terbaik di antara "
           "model DL, bukan yang terbaik secara keseluruhan. Dengan ~10 ribu ulasan, keunggulan DL memang sulit muncul.")
b = ev["public_benchmark"]
st.caption(f"Pembanding publik: {b['source']} ({b['url']}): " + "; ".join(f"{k} {v}" for k, v in b["metrics"].items()))

# ------------------------------------------------------------------------------ distribusi risiko
st.header("Status risiko 346 game")
cnt = summ["refund_risk"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk", "Insufficient Data"]).dropna().reset_index()
cnt.columns = ["status", "jumlah"]
cnt["label"] = cnt["status"].map(lambda s: f"{RISK[s][0]} {RISK[s][1]}")
ch = alt.Chart(cnt).mark_bar(cornerRadiusEnd=4, size=18).encode(
    y=alt.Y("label:N", sort=None, title=None), x=alt.X("jumlah:Q", title="jumlah game"),
    color=alt.value(SERIES[0]))
txt = alt.Chart(cnt).mark_text(align="left", dx=6, fontSize=12).encode(y=alt.Y("label:N", sort=None), x="jumlah:Q", text="jumlah:Q")
st.altair_chart(_style((ch + txt).properties(height=130)), width="stretch")
st.caption("Aturan status: High Risk bila rata-rata peluang positif < 0,55 atau turun ≥ 0,20 dari rasio historis; Medium Risk bila < 0,72 atau turun ≥ 0,10; "
           "Insufficient Data bila ulasan < 5.")

# ------------------------------------------------------------------------------ penjelajah
st.header("Jelajahi per game")
risky = summ[summ["n_recent_reviews"] >= 15].sort_values(["dl_avg_prob", "sentiment_drift"]).head(15)
st.markdown("**15 game dengan ulasan terbaru paling buruk** (minimal 15 ulasan):")
st.dataframe(risky[["game_name", "n_recent_reviews", "historical_pos_ratio", "dl_avg_prob", "sentiment_drift", "refund_risk"]].rename(columns={
    "game_name": "Game", "n_recent_reviews": "Ulasan", "historical_pos_ratio": "Rasio historis", "dl_avg_prob": "Rata-rata DL",
    "sentiment_drift": "Selisih (drift)", "refund_risk": "Status"}), hide_index=True, width="stretch")

nama = st.selectbox("Pilih game", sorted(summ["game_name"]), index=None, placeholder="Ketik untuk mencari…")
if nama:
    s = p.store.get(int(summ.loc[summ["game_name"] == nama, "appid"].iloc[0]))
    st.markdown(risk_badge(s["refund_risk"]) + f" &nbsp; sentimen **{s['dl_sentiment_score'] * 100:.0f}%** dari {s['n_recent_reviews']} ulasan "
                f"· selisih terhadap rasio historis **{s['sentiment_drift']:+.2f}**", unsafe_allow_html=True)
    a, b2 = st.columns(2)
    a.markdown("**Ulasan positif teratas**\n\n" + ("\n\n".join(f"> {q}" for q in s["quotes_pos"]) or "_tidak ada_"))
    b2.markdown("**Ulasan negatif teratas**\n\n" + ("\n\n".join(f"> {q}" for q in s["quotes_neg"]) or "_tidak ada_"))
