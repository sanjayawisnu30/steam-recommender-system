"""Uji: rumus re-ranking di `steam_ai.rerank` sama dengan keluaran tersimpan notebook GenAI (bagian 4),
lalu uji perilaku pada artefak nyata. Jalankan:  python tests/check_rerank_vs_notebook.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steam_ai.paths import ART_DIR                    # noqa: E402
from steam_ai.rerank import rerank                    # noqa: E402
from steam_ai.sentiment import SentimentStore         # noqa: E402

# (appid, nama, ml_score, dl_sentiment, risiko) -> final_score & rank_after dari keluaran notebook
NOTEBOOK = [
    (304050, "Trove", 0.94, 0.4029, "High Risk", 0.5589, 5),
    (4000, "Garry's Mod", 0.89, 0.9504, "Low Risk", 0.9081, 1),
    (291480, "Warface", 0.86, 0.4056, "High Risk", 0.5037, 6),
    (242760, "The Forest", 0.83, 0.9688, "Low Risk", 0.8716, 2),
    (620, "Portal 2", 0.80, 0.9216, "Low Risk", 0.8365, 3),
    (10, "Counter-Strike", 0.77, 0.9592, "Low Risk", 0.8268, 4),
]


class FakeStore:
    def get(self, appid):
        for a, _, _, dl, risk, _, _ in NOTEBOOK:
            if a == appid:
                return {"dl_sentiment_score": dl, "refund_risk": risk, "n_recent_reviews": 30, "sumber": "DL"}


def main():
    ok = True
    cands = pd.DataFrame([{"appid": a, "name": n, "genres": "", "price": 0.0, "ml_score": ml, "dorongan_utama": ""}
                          for a, n, ml, *_ in NOTEBOOK])
    out = rerank(cands, FakeStore(), top_n=6).set_index("name")
    for _, n, _, _, _, fs, rk in NOTEBOOK:
        good = abs(out.loc[n, "final_score"] - fs) < 1e-4 and int(out.loc[n, "rank_after"]) == rk
        ok &= good
        print(f"{'OK  ' if good else 'BEDA'} {n:15s} final={out.loc[n, 'final_score']:.4f} (notebook {fs}) rank {out.loc[n, 'rank_after']} (notebook {rk})")

    # artefak nyata: game tanpa data DL tetap tampil dan tidak dikenai penalti; High Risk turun
    store = SentimentStore.load()
    rec = joblib.load(ART_DIR / "recommender.joblib")
    risky = store.summary[store.summary["refund_risk"] == "High Risk"].index
    found_drop, found_no_dl = False, False
    for u in list(rec.user_ids[:400]):
        r = rerank(rec.recommend(int(u), 50), store, 10)
        hr = r[r["appid"].isin(risky)]
        if len(hr) and (hr["perubahan_rank"] < 0).all() and (r["penalti"][r["refund_risk"] == "High Risk"] == 0.22).all():
            found_drop = True
        nd = r[r["sumber_sentimen"] != "DL"]
        if len(nd) and (nd["penalti"] == 0).all() and (nd["refund_risk"] == "Historical Only").all():
            found_no_dl = True
        if found_drop and found_no_dl:
            break
    print(f"{'OK  ' if found_drop else 'GAGAL'} game High Risk di hasil nyata mendapat penalti 0,22 dan turun peringkat")
    print(f"{'OK  ' if found_no_dl else 'GAGAL'} game tanpa data DL tetap tampil (Historical Only, tanpa penalti)")
    ok = ok and found_drop and found_no_dl
    print("\nRE-RANKING SAMA DENGAN NOTEBOOK & PERILAKU SESUAI" if ok else "\nADA MASALAH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
