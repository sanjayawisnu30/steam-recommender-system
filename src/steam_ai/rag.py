"""Bahan konteks per game untuk GenAI (RAG): deskripsi, spesifikasi PC, banner, dan kutipan ulasan DL.

Sumber: artifacts/rag_index.joblib (dibuat oleh notebook GenAI_RAG_Pipeline). Isinya docs_df (3.500 game),
vectorizer TF-IDF, dan matriks dokumen. Game di luar indeks tetap dilayani dengan data seadanya
(`fallback_context`), ditandai `spek_tersedia=False`.

Panjang teks dipangkas seperti di notebook (deskripsi 220, spek 260, kutipan 260 karakter) agar prompt ringkas.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .paths import ART_DIR

MAX_DESC, MAX_SPEC, MAX_QUOTE, MAX_QUOTES_PER_SIDE = 220, 260, 260, 2
NO_SPEC = "Spesifikasi PC tidak tersedia di katalog."


def _clip(text, n: int) -> str:
    t = str(text or "").strip()
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


# Perluasan kueri Indonesia -> istilah Inggris (deskripsi Steam berbahasa Inggris). Frasa dicocokkan lebih dulu.
_ID_EN_PHRASE = {
    "bertahan hidup": "survival", "dunia terbuka": "open world", "teka-teki": "puzzle", "teka teki": "puzzle",
    "tembak-menembak": "shooter", "tembak menembak": "shooter",
    "bermain bersama": "co-op multiplayer", "main bareng": "co-op multiplayer", "main bersama": "co-op multiplayer",
    "luar angkasa": "space", "cerita bagus": "story rich", "satu pemain": "singleplayer",
}
_ID_EN = {
    "kooperatif": "cooperative co-op", "koop": "co-op", "lucu": "humor funny", "humor": "humor", "ringan": "casual",
    "santai": "casual relaxing", "strategi": "strategy", "petualangan": "adventure", "balapan": "racing", "balap": "racing",
    "horor": "horror", "seram": "horror", "olahraga": "sports", "simulasi": "simulation", "gratis": "free to play",
    "murah": "indie", "cerita": "story", "membangun": "building", "bangun": "building", "perang": "war", "fantasi": "fantasy",
    "tembak": "shooter", "aksi": "action", "sendiri": "singleplayer", "solo": "singleplayer", "multipemain": "multiplayer",
    "teman": "multiplayer co-op", "bareng": "co-op multiplayer", "pertarungan": "fighting", "bertarung": "fighting",
    "memasak": "cooking", "pertanian": "farming", "bertani": "farming", "misteri": "mystery", "detektif": "detective",
    "labirin": "maze", "robot": "robot", "zombi": "zombie", "zombie": "zombie", "naga": "dragon", "sihir": "magic",
    # "laptop"/"ram"/"spek" sengaja tidak diperluas: teks "PC Requirements: Minimum..." ada di SEMUA dokumen, jadi tidak diskriminatif.
}
_ID_STOP = {"yang", "dan", "untuk", "di", "ke", "dari", "dengan", "atau", "itu", "ini", "saya", "aku", "mau", "cari", "carikan",
            "game", "permainan", "apa", "mana", "yg", "dong", "ya", "bisa", "ada", "paling", "sangat", "banget", "agar", "supaya",
            "tanpa", "pakai", "laptop", "ram", "spek", "spesifikasi", "yang", "sebuah", "para", "nya", "lebih", "kartu", "grafis", "mahal"}


def expand_query(q: str) -> str:
    """Terjemahkan istilah Indonesia umum ke istilah Inggris dan buang kata sambung Indonesia (aman untuk kueri Inggris)."""
    t = " " + re.sub(r"\s+", " ", q.lower()) + " "
    extra = []
    for ph, en in _ID_EN_PHRASE.items():
        if f" {ph} " in t or f" {ph}," in t or f" {ph}." in t or ph in t:
            extra.append(en)
            t = t.replace(ph, " ")
    words = []
    for w in re.findall(r"[a-z0-9\-]+", t):
        if w in _ID_EN:
            extra.append(_ID_EN[w])
        elif w not in _ID_STOP:
            words.append(w)
    return " ".join(words + extra).strip() or q


class RagIndex:
    def __init__(self, docs_df: pd.DataFrame, vectorizer, doc_matrix):
        self.docs = docs_df.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.doc_matrix = doc_matrix
        self.pos = {int(a): i for i, a in enumerate(self.docs["appid"])}

    @classmethod
    def load(cls, art_dir: Path = ART_DIR) -> "RagIndex":
        d = joblib.load(art_dir / "rag_index.joblib")
        return cls(d["docs_df"], d["vectorizer"], d["doc_matrix"])

    def has(self, appid: int) -> bool:
        return int(appid) in self.pos

    def context(self, appid: int, quotes_pos=None, quotes_neg=None) -> dict | None:
        """Konteks satu game dari indeks. Kutipan bisa disuplai dari SentimentStore (lebih baru); bila None, pakai indeks."""
        i = self.pos.get(int(appid))
        if i is None:
            return None
        r = self.docs.iloc[i]
        qp = quotes_pos if quotes_pos is not None else json.loads(r["top_positive_quotes"] or "[]")
        qn = quotes_neg if quotes_neg is not None else json.loads(r["top_negative_quotes"] or "[]")
        specs = str(r["pc_specs"] or "")
        return {
            "deskripsi": _clip(r["short_description"], MAX_DESC),
            "spek_pc": _clip(specs, MAX_SPEC),
            "spek_tersedia": bool(specs) and specs != NO_SPEC,
            "banner": str(r["header_image"] or ""),
            "kutipan_pos": [_clip(q, MAX_QUOTE) for q in qp[:MAX_QUOTES_PER_SIDE]],
            "kutipan_neg": [_clip(q, MAX_QUOTE) for q in qn[:MAX_QUOTES_PER_SIDE]],
            "tags": str(r["steamspy_tags"] or ""),
        }

    @staticmethod
    def fallback_context(short_description="", tags="") -> dict:
        """Untuk game di luar indeks: hanya deskripsi/tag dari katalog recommender; tanpa spek, banner, dan kutipan."""
        return {"deskripsi": _clip(short_description, MAX_DESC), "spek_pc": NO_SPEC, "spek_tersedia": False,
                "banner": "", "kutipan_pos": [], "kutipan_neg": [], "tags": str(tags or "")}

    def search(self, query: str, k: int = 5, expand: bool = True, popularity_prior: float = 0.5) -> pd.DataFrame:
        """Pencarian bebas (untuk Tanya Jawab): game paling cocok dengan pertanyaan.

        - Pertanyaan berbahasa Indonesia diperluas ke istilah Inggris (deskripsi Steam berbahasa Inggris).
        - TF-IDF murni cenderung mengangkat judul obscure, jadi skor teks diseimbangkan dengan jumlah ulasan game:
          skor = kecocokan_teks_ternormalisasi x ((1 - prior) + prior x popularitas_log). prior=0 -> TF-IDF murni.
        """
        q = expand_query(query) if expand else query
        sim = cosine_similarity(self.vectorizer.transform([q]), self.doc_matrix).ravel()
        if sim.max() > 0:
            pop = np.log1p(self.docs["total_ratings"].fillna(0).to_numpy(dtype=float))
            pop = pop / pop.max() if pop.max() > 0 else pop
            score = (sim / sim.max()) * ((1 - popularity_prior) + popularity_prior * pop)
        else:
            score = sim
        top = np.argsort(-score, kind="stable")[:k]
        out = self.docs.iloc[top][["appid", "name", "genres", "price"]].copy()
        out["skor_rag"] = np.round(score[top], 3)
        return out
