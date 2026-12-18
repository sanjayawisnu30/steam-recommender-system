"""Re-ranking sadar-sentimen: gabungkan skor ML recommender dengan skor sentimen DL.

Rumus dipindahkan APA ADANYA dari notebook GenAI_RAG_Pipeline.ipynb (bagian 4):
    skor_akhir = clip(0,70 * skor_ML + 0,30 * sentimen - penalti, 0, 1)
    penalti    = 0,22 (High Risk) | 0,08 (Medium Risk) | 0 (lainnya, termasuk Historical Only)
Game tanpa skor DL memakai rasio ulasan historis (atau 0,75) dan tidak dikenai penalti.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sentiment import SentimentStore

W_ML, W_DL = 0.70, 0.30
PENALTI = {"High Risk": 0.22, "Medium Risk": 0.08}


def rerank(cands: pd.DataFrame, store: SentimentStore, top_n: int = 10) -> pd.DataFrame:
    """cands: keluaran Recommender.recommend (kolom appid, name, genres, price, ml_score, dorongan_utama).

    Mengembalikan top_n baris dengan kolom tambahan: rank_before, rank_after, perubahan_rank,
    refund_risk, n_recent_reviews, dl_sentiment_score, sumber_sentimen, penalti, final_score.
    """
    df = cands.reset_index(drop=True).copy()
    df["rank_before"] = np.arange(1, len(df) + 1)
    info = [store.get(a) for a in df["appid"]]
    df["refund_risk"] = [i["refund_risk"] for i in info]
    df["n_recent_reviews"] = [i["n_recent_reviews"] for i in info]
    df["dl_sentiment_score"] = [round(i["dl_sentiment_score"], 4) for i in info]
    df["sumber_sentimen"] = [i["sumber"] for i in info]
    df["penalti"] = df["refund_risk"].map(PENALTI).fillna(0.0)
    df["final_score"] = np.clip(W_ML * df["ml_score"] + W_DL * df["dl_sentiment_score"] - df["penalti"], 0, 1).round(4)
    out = df.sort_values("final_score", ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    out["rank_after"] = np.arange(1, len(out) + 1)
    out["perubahan_rank"] = out["rank_before"] - out["rank_after"]
    return out
