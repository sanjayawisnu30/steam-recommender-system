"""Orkestrasi end-to-end: pilih user / preferensi -> kandidat -> re-ranking sentimen -> konteks RAG -> ringkasan GenAI.

    p = Pipeline.load()
    hasil = p.ask(user_id=151603712)                                   # user dengan riwayat
    hasil = p.ask(tags=["Co-op", "Survival"], favorit=["Portal 2"])    # user baru (cold start)

Hanya langkah GenAI yang memanggil jaringan; sisanya membaca artefak lokal. Kegagalan GenAI tidak pernah
menggagalkan rekomendasi: kartu tetap tampil dan ringkasan jatuh ke templat statis.
"""
from __future__ import annotations

import time

import joblib

from .genai import DiskCache, GeminiClient, artifact_version, summarize
from .paths import ART_DIR
from .rag import RagIndex
from .recommender import Recommender  # noqa: F401  (diperlukan joblib untuk memuat objek)
from .rerank import rerank
from .sentiment import SentimentStore

BASIS = {
    "hybrid": "berdasarkan game yang kamu mainkan dan pemain bergaya serupa",
    "light": "berdasarkan game yang kamu mainkan dan pemain bergaya serupa",
    "cold_preferensi": "berdasarkan preferensi yang kamu pilih",
    "cold_favorit": "berdasarkan game favorit yang kamu pilih",
    "cold_populer": "sedang populer di kalangan pemain Steam",
}


class Pipeline:
    def __init__(self, rec: Recommender, store: SentimentStore, rag: RagIndex,
                 client: GeminiClient | None = None, cache: DiskCache | None = None, version: str = ""):
        self.rec, self.store, self.rag = rec, store, rag
        self.client, self.cache, self.version = client, cache, version
        self._items = rec.items_df.set_index("appid")

    @classmethod
    def load(cls, use_cache: bool = True) -> "Pipeline":
        rec = joblib.load(ART_DIR / "recommender.joblib")
        return cls(rec, SentimentStore.load(), RagIndex.load(), GeminiClient(),
                   DiskCache() if use_cache else None, artifact_version())

    # ------------------------------------------------------------------ pembantu
    def _kandidat(self, user_id, tags, favorit, pool):
        if user_id is not None:
            if not self.rec.has_user(user_id):
                raise KeyError(f"user {user_id} tidak ada di data")
            return self.rec.recommend(user_id, pool), []
        if tags:
            df = self.rec.recommend_from_preferences(tags, favorit or (), pool)
            return df, list(df.attrs.get("tag_tak_dikenal", []))
        df = self.rec.recommend_from_games(list(favorit or []), pool)
        return df, [f"game tidak dikenali: {u}" for u in df.attrs.get("unknown", [])]

    def _kartu(self, ranked) -> list[dict]:
        kartu = []
        for r in ranked.to_dict("records"):
            aid = int(r["appid"])
            s = self.store.get(aid)
            ctx = self.rag.context(aid, s["quotes_pos"] or None, s["quotes_neg"] or None)
            if ctx is None:
                it = self._items.loc[aid]
                ctx = self.rag.fallback_context(it.get("short_description", ""), it.get("steamspy_tags", ""))
            kartu.append({
                "appid": aid, "name": r["name"], "genres": r["genres"], "price": float(r["price"]),
                "ml_score": float(r["ml_score"]), "final_score": float(r["final_score"]),
                "dorongan_utama": r["dorongan_utama"], "rank_before": int(r["rank_before"]),
                "rank_after": int(r["rank_after"]), "perubahan_rank": int(r["perubahan_rank"]),
                "refund_risk": r["refund_risk"], "n_recent_reviews": int(r["n_recent_reviews"]),
                "dl_sentiment_score": float(r["dl_sentiment_score"]), "sumber_sentimen": r["sumber_sentimen"],
                "alasan": "", "catatan_risiko": "", **ctx,
            })
        return kartu

    # ------------------------------------------------------------------ API utama
    def ask(self, user_id=None, tags=None, favorit=None, top_n: int = 10, pool: int = 30, use_llm: bool = True) -> dict:
        t0 = time.time()
        cands, peringatan = self._kandidat(user_id, tags, favorit, pool)
        jalur = cands.attrs.get("jalur", "hybrid")
        ranked = rerank(cands, self.store, top_n)
        kartu = self._kartu(ranked)
        basis = BASIS.get(jalur, BASIS["hybrid"])

        if user_id is not None:                    # profil untuk prompt: nama game saja, TANPA User ID
            profil = "game yang sering dimainkan: " + ", ".join(self.rec.played_games(user_id, 5))
        else:
            bagian = []
            if tags:
                bagian.append("tag pilihan: " + ", ".join(tags))
            if favorit:
                bagian.append("game favorit: " + ", ".join(favorit))
            profil = "; ".join(bagian) or None
        ringkas = summarize(basis, jalur, kartu, self.client if use_llm else None, self.cache, self.version, profil)
        for k in kartu:
            a = ringkas["alasan"].get(k["appid"], {})
            k["alasan"], k["catatan_risiko"] = a.get("alasan", ""), a.get("catatan_risiko", "")

        info = {}
        if user_id is not None:
            info = {"user_id": int(user_id), "n_game": self.rec.n_played(user_id),
                    "riwayat": self.rec.played_games(user_id, 5),
                    "pemain_serupa": self.rec.similar_players(user_id, 3).to_dict("records")}
        return {
            "jalur": jalur, "basis": basis, "user": info, "kartu": kartu,
            "ringkasan": ringkas["ringkasan"], "catatan_data": ringkas["catatan_data"],
            "sumber_ringkasan": ringkas["sumber"], "model": ringkas["model"],
            "peringatan": peringatan, "detik": round(time.time() - t0, 2),
        }
