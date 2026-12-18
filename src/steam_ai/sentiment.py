"""Akses skor sentimen DL per game (artifacts/game_sentiment_summary.parquet).

Game yang tidak punya skor DL tetap dilayani: sentimen diisi dari rasio ulasan historis di katalog
(positive / (positive + negative) pada steam.csv); bila itu juga kosong, dipakai DEFAULT_SENTIMENT.
Statusnya ditandai "Historical Only" supaya UI dan GenAI bisa menyebut bahwa tidak ada data ulasan terbaru.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ART_DIR, DATA_DIR

DEFAULT_SENTIMENT = 0.75
HISTORICAL_ONLY = "Historical Only"


class SentimentStore:
    def __init__(self, summary: pd.DataFrame, hist_ratio: dict[int, float]):
        self.summary = summary.drop_duplicates("appid").set_index("appid")
        self.hist_ratio = hist_ratio

    @classmethod
    def load(cls, art_dir: Path = ART_DIR, data_dir: Path = DATA_DIR) -> "SentimentStore":
        summary = pd.read_parquet(art_dir / "game_sentiment_summary.parquet")
        cat = pd.read_csv(data_dir / "steam.csv", usecols=["appid", "positive_ratings", "negative_ratings"]).drop_duplicates("appid")
        tot = cat["positive_ratings"].fillna(0) + cat["negative_ratings"].fillna(0)
        ratio = np.where(tot > 0, cat["positive_ratings"].fillna(0) / tot.where(tot > 0, 1), np.nan)
        return cls(summary, {int(a): float(r) for a, r in zip(cat["appid"], ratio) if not np.isnan(r)})

    def has_dl(self, appid: int) -> bool:
        return int(appid) in self.summary.index

    def get(self, appid: int) -> dict:
        """Ringkasan sentimen satu game: skor, status risiko, jumlah ulasan, sumber, dan kutipan."""
        aid = int(appid)
        if aid in self.summary.index:
            r = self.summary.loc[aid]
            return {
                "appid": aid, "sumber": "DL", "dl_sentiment_score": float(r["dl_avg_prob"]),
                "refund_risk": str(r["refund_risk"]), "n_recent_reviews": int(r["n_recent_reviews"]),
                "sentiment_drift": float(r["sentiment_drift"]),
                "quotes_pos": json.loads(r["top_positive_quotes"]), "quotes_neg": json.loads(r["top_negative_quotes"]),
            }
        hist = self.hist_ratio.get(aid)
        return {
            "appid": aid, "sumber": "historis" if hist is not None else "default",
            "dl_sentiment_score": float(hist if hist is not None else DEFAULT_SENTIMENT),
            "refund_risk": HISTORICAL_ONLY, "n_recent_reviews": 0, "sentiment_drift": 0.0,
            "quotes_pos": [], "quotes_neg": [],
        }
