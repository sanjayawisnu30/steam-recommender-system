"""Hybrid recommender (4 komponen) + jalur light + jalur cold start.

Logika inti `rank_vector` dipindahkan APA ADANYA dari `build_hybrid_recommender` di bagian 8
notebook Recommender_System2.ipynb, supaya hasilnya identik. Yang ditambahkan di sini:
  - kelas `Recommender` yang bisa disimpan/dimuat (joblib),
  - `route()`        : memilih jalur dari jumlah game yang dimainkan,
  - `recommend_from_preferences()` : cold start dari genre/tag pilihan user,
  - `similar_players()` : "pemain serupa" (tetangga user-based CF).

Hasil tuning dari notebook (validation): bobot [Popularitas, Content, User-CF, Item-CF] = [1, 1, 1, 2]
(satuan 1/5), k tetangga = 1000, item-CF memakai input biner (main / tidak).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import normalize_name

COMPONENTS = ["Popularitas", "Content-based", "User-based CF", "Item-based CF"]

BEST_WEIGHTS = (1, 1, 1, 2)   # hasil tuning notebook (validation)
BEST_K = 1000                 # jumlah tetangga user-based CF terbaik (validation)

# Hasil evaluasi Fase 2 (scripts/03_eval_routes.py -> artifacts/route_eval.json):
#  - Ambang: user dengan < 3 game memakai jalur "light". Pada 1-2 game, bobot hybrid notebook
#    (Item-CF 0,4) kalah dari popularitas saja; bobot light di bawah menang signifikan atas keduanya.
#  - LIGHT_WEIGHTS dipilih di validation (gabungan m=1 dan m=2): Pop 0,2 / Content 0,2 / User-CF 0,6 / Item-CF 0.
#    Content-based murni paling lemah di semua kelompok (NDCG ~0,08), jadi TIDAK dijadikan penentu.
MIN_HYBRID_GAMES = 3
LIGHT_WEIGHTS = (1, 1, 3, 0)  # satuan 1/5, urutan = COMPONENTS
# Cold start dari tag: skor = popularitas x (PREF_SOFT + porsi tag pilihan yang cocok dengan game).
# Campuran cosine-tag + popularitas dengan porsi tag besar ternyata JAUH lebih buruk dari populer saja
# (NDCG 0,07 pada bobot tag 0,7 vs 0,37 populer saja); bentuk perkalian ini terbaik (0,40).
PREF_SOFT = 0.1


class Recommender:
    def __init__(self, items_df: pd.DataFrame, R: csr_matrix, user_ids, weights=BEST_WEIGHTS,
                 k_neighbors: int = BEST_K, item_binary: bool = True):
        self.items_df = items_df.reset_index(drop=True)
        self.R = R.tocsr()
        self.user_ids = np.asarray(user_ids)
        self.weights = np.asarray(weights, dtype=float)
        self.k_neighbors = int(k_neighbors)
        self.item_binary = bool(item_binary)
        self.mode_weights = {"hybrid": self.weights.copy(), "light": np.asarray(LIGHT_WEIGHTS, dtype=float)}

        feats = self.items_df["features"].fillna("")
        self.vec = CountVectorizer()
        self.X = self.vec.fit_transform(feats)
        self.cosine_sim = cosine_similarity(self.X)                       # (n_items x n_items)
        self.pop = np.asarray((self.R > 0).sum(axis=0)).ravel().astype(float)
        self.isim = cosine_similarity(self.R.T)
        np.fill_diagonal(self.isim, 0)

        self.user_row = {u: i for i, u in enumerate(self.user_ids)}
        self.name_to_idx: dict[str, int] = {}
        for i, nm in enumerate(self.items_df["name"]):
            self.name_to_idx.setdefault(normalize_name(nm), i)

    # ------------------------------------------------------------------ inti (identik dengan notebook)
    @staticmethod
    def _norm(v, played):
        v = np.clip(v, 0, None)
        v[played > 0] = 0
        mx = v.max()
        return v / mx if mx > 0 else v

    def components(self, played, self_idx=None):
        """Skor 4 komponen (sudah dinormalisasi 0..1, game yang sudah dimainkan = 0), bentuk (4, n_items)."""
        item_input = (lambda v: (v > 0).astype(float)) if self.item_binary else (lambda v: v)
        has_history = (played > 0).any()
        comps = [self.pop.copy()]
        if has_history:
            comps.append(self.cosine_sim[int(played.argmax())].copy())                   # content: game utama
            sims = cosine_similarity(csr_matrix(played.reshape(1, -1)), self.R).ravel()
            if self_idx is not None:
                sims[self_idx] = 0
            k = min(self.k_neighbors, len(sims) - 1)
            nn = np.argpartition(-sims, k)[:k]
            comps.append(np.asarray(self.R[nn].T @ sims[nn]).ravel())                    # user-based CF
            comps.append(item_input(played) @ self.isim)                                 # item-based CF
        else:
            comps += [np.zeros_like(self.pop)] * 3                                       # tanpa riwayat: hanya popularitas
        return np.vstack([self._norm(c, played) for c in comps])

    def rank_vector(self, played, self_idx=None, top_n=10, weights=None):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)
        w = w / w.sum()
        has_history = (played > 0).any()
        comps = self.components(played, self_idx)
        score = (w[:, None] * comps).sum(axis=0) if has_history else comps[0]
        top = np.argsort(-score, kind="stable")[:top_n]
        top = top[score[top] > 0]
        return top, score[top], comps[:, top]

    def _to_frame(self, top, sc, comps, weights=None, jalur=None):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)
        w = w / w.sum()
        it = self.items_df.iloc[top]
        df = pd.DataFrame({
            "appid": it["appid"].to_numpy(),
            "name": it["name"].to_numpy(),
            "genres": it["genres"].to_numpy(),
            "price": it["price"].to_numpy(),
            "ml_score": np.round(sc, 4),
            "dorongan_utama": [COMPONENTS[int(np.argmax(w * comps[:, j]))] for j in range(len(top))],
        })
        if jalur:
            df.attrs["jalur"] = jalur
        return df

    # ------------------------------------------------------------------ routing
    def n_played(self, user_id) -> int:
        if user_id not in self.user_row:
            return 0
        return int((self.R[self.user_row[user_id]] > 0).sum())

    @staticmethod
    def route(n_games: int) -> str:
        """'cold' (0 game) | 'light' (riwayat sangat sedikit) | 'hybrid' (riwayat cukup)."""
        if n_games <= 0:
            return "cold"
        return "light" if n_games < MIN_HYBRID_GAMES else "hybrid"

    # ------------------------------------------------------------------ API publik
    def has_user(self, user_id) -> bool:
        return user_id in self.user_row

    def played_games(self, user_id, n=5) -> list[str]:
        row = self.R[self.user_row[user_id]]
        return list(self.items_df["name"].iloc[row.indices[np.argsort(-row.data)][:n]])

    def recommend(self, user_id, top_n=10) -> pd.DataFrame:
        if user_id not in self.user_row:
            raise KeyError(f"user {user_id} tidak ada di data; pakai recommend_from_games/preferences untuk user baru")
        i = self.user_row[user_id]
        jalur = self.route(self.n_played(user_id))
        w = self.mode_weights.get(jalur, self.weights)
        top, sc, comps = self.rank_vector(self.R[i].toarray().ravel(), self_idx=i, top_n=top_n, weights=w)
        return self._to_frame(top, sc, comps, w, jalur)

    def recommend_from_games(self, game_names, top_n=10, hours=10.0) -> pd.DataFrame:
        played = np.zeros(self.R.shape[1])
        unknown = []
        for nm in game_names:
            idx = self.name_to_idx.get(normalize_name(nm))
            if idx is None:
                unknown.append(nm)
            else:
                played[idx] = np.log1p(hours)
        top, sc, comps = self.rank_vector(played, top_n=top_n)
        df = self._to_frame(top, sc, comps, jalur="cold_favorit" if (played > 0).any() else "cold_populer")
        df.attrs["unknown"] = unknown
        return df

    def _tag_membership(self) -> dict[str, np.ndarray]:
        """tag/genre (huruf kecil) -> larik boolean (n_items): apakah game itu memilikinya."""
        if getattr(self, "_tag_mem", None) is None:
            mem: dict[str, np.ndarray] = {}
            for i, (t, g) in enumerate(zip(self.items_df["steamspy_tags"].fillna(""), self.items_df["genres"].fillna(""))):
                for tg in {x.strip().lower() for x in (t + ";" + g).split(";") if x.strip()}:
                    mem.setdefault(tg, np.zeros(len(self.items_df), dtype=bool))[i] = True
            self._tag_mem = mem
        return self._tag_mem

    def recommend_from_preferences(self, tags, favorit=(), top_n=10) -> pd.DataFrame:
        """Cold start: genre/tag pilihan user (+ game favorit opsional) -> daftar rekomendasi.

        - Ada favorit  : separuh skor dari hybrid game favorit, separuh dari skor tag di bawah.
        - Skor tag     : popularitas x (PREF_SOFT + porsi tag pilihan yang dimiliki game).
        - Tag tak valid / kosong, tanpa favorit : populer.
        Tag yang tidak dikenali dicatat di `df.attrs["tag_tak_dikenal"]`.
        """
        mem = self._tag_membership()
        tags = [str(t).strip().lower() for t in (tags or []) if str(t).strip()]
        valid = [t for t in tags if t in mem]
        unknown = [t for t in tags if t not in mem]
        if not valid:
            df = self.recommend_from_games(list(favorit), top_n=top_n)
            df.attrs["tag_tak_dikenal"] = unknown
            return df

        played = np.zeros(self.R.shape[1])
        for nm in favorit:
            idx = self.name_to_idx.get(normalize_name(nm))
            if idx is not None:
                played[idx] = np.log1p(10.0)
        pop_n = self._norm(self.pop.copy(), played)
        frac = np.mean([mem[t] for t in valid], axis=0)
        base = pop_n * (PREF_SOFT + frac)
        base = base / base.max() if base.max() > 0 else base
        if (played > 0).any():
            top_h, _, _ = self.rank_vector(played, top_n=self.R.shape[1])
            hyb = np.zeros(self.R.shape[1])
            hyb[top_h] = np.linspace(1.0, 0.0, len(top_h), endpoint=False)   # peringkat -> skor 0..1
            base = 0.5 * base + 0.5 * hyb
            base[played > 0] = 0
        top = np.argsort(-base, kind="stable")[:top_n]
        top = top[base[top] > 0]
        it = self.items_df.iloc[top]
        df = pd.DataFrame({
            "appid": it["appid"].to_numpy(), "name": it["name"].to_numpy(),
            "genres": it["genres"].to_numpy(), "price": it["price"].to_numpy(),
            "ml_score": np.round(base[top], 4),
            "dorongan_utama": np.where(frac[top] > 0, "Populer & cocok tag pilihan", "Popularitas"),
        })
        df.attrs["jalur"] = "cold_preferensi"
        df.attrs["tag_tak_dikenal"] = unknown
        return df

    def similar_players(self, user_id, n=5) -> pd.DataFrame:
        """Pemain dengan selera mirip (tetangga user-based CF): ukuran riwayat, game yang sama, game baru."""
        i = self.user_row[user_id]
        mine = self.R[i]
        sims = cosine_similarity(mine, self.R).ravel()
        sims[i] = 0
        nn = np.argsort(-sims, kind="stable")[:n]
        mine_set = set(mine.indices)
        rows = []
        for r, j in enumerate(nn, 1):
            theirs = set(self.R[j].indices)
            rows.append({
                "peringkat": r, "kemiripan": round(float(sims[j]), 3), "jumlah_game": len(theirs),
                "game_sama": len(theirs & mine_set), "game_baru_untukmu": len(theirs - mine_set),
            })
        return pd.DataFrame(rows)

    def available_tags(self, top_n=40) -> list[str]:
        """Tag SteamSpy terbanyak, untuk pilihan di onboarding cold start."""
        t = self.items_df["steamspy_tags"].dropna().str.split(";").explode().value_counts()
        return list(t.head(top_n).index)
