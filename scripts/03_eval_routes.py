"""Fase 2: tetapkan ambang jalur (hybrid / light / cold) dan bobot cold start dari evaluasi.

Notebook hanya mengevaluasi user dengan >= 3 game. Untuk user dengan riwayat 1-2 game kita
SIMULASIKAN: ambil user yang punya cukup game, sembunyikan sebagian, sisakan hanya `m` game
sebagai "riwayat yang diketahui" (m = 1, 2, 3, 5, 10), lalu uji tebakan game yang disembunyikan.
Matriks train dibangun ulang tanpa pasangan yang disembunyikan (tidak ada kebocoran).

Bagian B menguji cold start dari preferensi: tag pilihan user disimulasikan dari tag yang paling
sering muncul di game miliknya (batas ATAS realistis: user nyata bisa kurang konsisten).

Jalankan:  python scripts/03_eval_routes.py     (hasil: artifacts/route_eval.json)
"""
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steam_ai.paths import ART_DIR                       # noqa: E402
from steam_ai.recommender import Recommender, COMPONENTS  # noqa: E402

SEED, K, N_USERS = 42, 10, 1500
M_LIST = [1, 2, 3, 5, 10]
GRID = np.array([w for w in itertools.product(range(6), repeat=4) if sum(w) == 5], dtype=float) / 5   # 56 kombinasi
W_NOW = np.array([1, 1, 1, 2]) / 5                        # bobot hybrid hasil tuning notebook
W_CONTENT = np.array([0, 1, 0, 0.0])
W_POP = np.array([1, 0, 0, 0.0])
LOG2 = np.log2(np.arange(2, K + 2))


def metrics(top, test_set):
    rel = np.array([i in test_set for i in top[:K]] + [False] * max(0, K - len(top)), dtype=float)[:K]
    dcg = (rel / LOG2).sum()
    idcg = (1 / np.log2(np.arange(2, min(len(test_set), K) + 2))).sum()
    return dcg / idcg, float(rel.sum() > 0)


def top_k_rows(scores):
    """scores (n_combo, n_items) -> top-K indeks urut per baris."""
    part = np.argpartition(-scores, K, axis=1)[:, :K]
    order = np.take_along_axis(-scores, part, axis=1).argsort(axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def boot_ci(x, n=1000, seed=0):
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return x.mean(), (hi - lo) / 2


def paired(a, b, n=2000, seed=1):
    d = a - b
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return d.mean(), lo, hi


def eval_group(rec_full, m, rng):
    R = rec_full.R.tocsr()
    n_played = np.diff(R.indptr)
    pool = np.where(n_played >= m + 1)[0]
    users = np.sort(rng.choice(pool, size=min(N_USERS, len(pool)), replace=False))
    hidden = {}
    drop_rows, drop_cols = [], []
    for u in users:
        items = R[u].indices
        keep = rng.choice(items, size=m, replace=False)
        hid = np.setdiff1d(items, keep)
        hidden[u] = set(int(i) for i in hid)
        drop_rows += [u] * len(hid)
        drop_cols += list(hid)
    coo = R.tocoo()
    key = coo.row.astype(np.int64) * R.shape[1] + coo.col
    dkey = np.array(drop_rows, dtype=np.int64) * R.shape[1] + np.array(drop_cols)
    mask = ~np.isin(key, dkey)
    R_train = csr_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=R.shape)
    rec = Recommender(rec_full.items_df, R_train, rec_full.user_ids)

    rows = []   # per user: ndcg/hit untuk tiap kombinasi bobot (grid) -> (56, 2)
    for u in users:
        played = R_train[u].toarray().ravel()
        comps = rec.components(played, self_idx=int(u))                   # (4, n_items)
        scores = GRID @ comps                                             # (56, n_items)
        scores = np.where(played[None, :] > 0, -np.inf, scores)
        tops = top_k_rows(scores)
        tops = [t[scores[i, t] > 0] for i, t in enumerate(tops)]
        rows.append([metrics(t, hidden[u]) for t in tops])
    return users, np.array(rows)                                          # (n_user, 56, 2)


def part_a():
    rec_full = joblib.load(ART_DIR / "recommender.joblib")
    idx_now = int(np.where((GRID == W_NOW).all(axis=1))[0][0])
    idx_cont = int(np.where((GRID == W_CONTENT).all(axis=1))[0][0])
    idx_pop = int(np.where((GRID == W_POP).all(axis=1))[0][0])
    out = {}
    val_means, test_nd = {}, {}
    print("=== A. Jalur berdasarkan jumlah game yang diketahui (NDCG@10, user test) ===")
    print(f"{'m':>3} {'n_user':>7} | {'Populer':>9} {'Content':>9} {'Hybrid (bobot kini)':>20} {'Terbaik di validation':>26} | beda hybrid-content [CI95]")
    for m in M_LIST:
        t0 = time.time()
        rng = np.random.default_rng(SEED + m)
        users, M = eval_group(rec_full, m, rng)
        perm = np.random.default_rng(SEED).permutation(len(users))
        val, test = perm[: len(perm) // 2], perm[len(perm) // 2:]
        best = int(np.argmax(M[val, :, 0].mean(axis=0)))
        nd = M[test, :, 0]
        val_means[m] = M[val, :, 0].mean(axis=0)
        test_nd[m] = nd
        d, lo, hi = paired(nd[:, idx_now], nd[:, idx_cont])
        mp, hp = boot_ci(nd[:, idx_pop]); mc, hc = boot_ci(nd[:, idx_cont]); mh, hh = boot_ci(nd[:, idx_now]); mb, hb = boot_ci(nd[:, best])
        wbest = " ".join(f"{n[:3]}{w:.1f}" for n, w in zip(COMPONENTS, GRID[best]) if w)
        print(f"{m:>3} {len(users):>7} | {mp:.3f}±{hp:.3f} {mc:.3f}±{hc:.3f} {mh:.3f}±{hh:.3f}        {mb:.3f}±{hb:.3f} ({wbest}) | {d:+.3f} [{lo:+.3f},{hi:+.3f}] ({time.time()-t0:.0f}s)")
        out[str(m)] = {
            "n_user_test": int(len(test)),
            "ndcg_populer": round(mp, 4), "ndcg_content": round(mc, 4), "ndcg_hybrid_kini": round(mh, 4),
            "hit_hybrid_kini": round(float(M[test, idx_now, 1].mean()), 4),
            "bobot_terbaik_validation": GRID[best].tolist(), "ndcg_bobot_terbaik": round(mb, 4),
            "beda_hybrid_vs_content": [round(d, 4), round(lo, 4), round(hi, 4)],
        }
    # Bobot gabungan untuk jalur "light" (m = 1, 2) dan "hybrid" (m >= 3), dipilih dari VALIDATION
    for nama, ms in (("light_m1_m2", (1, 2)), ("hybrid_m3_m10", (3, 5, 10))):
        pooled = np.mean([val_means[m] for m in ms], axis=0)
        b = int(np.argmax(pooled))
        print(f"\nBobot gabungan {nama} (dipilih di validation): " + ", ".join(f"{n} {w:.1f}" for n, w in zip(COMPONENTS, GRID[b])))
        res = {}
        for m in ms:
            d, lo, hi = paired(test_nd[m][:, b], test_nd[m][:, idx_now])
            res[str(m)] = {"ndcg_bobot_gabungan": round(float(test_nd[m][:, b].mean()), 4), "ndcg_hybrid_kini": round(float(test_nd[m][:, idx_now].mean()), 4),
                           "beda": [round(d, 4), round(lo, 4), round(hi, 4)]}
            print(f"   m={m}: gabungan {test_nd[m][:, b].mean():.3f} vs bobot kini {test_nd[m][:, idx_now].mean():.3f} vs populer {test_nd[m][:, idx_pop].mean():.3f} | beda {d:+.3f} [{lo:+.3f},{hi:+.3f}]")
        out["bobot_" + nama] = {"bobot": GRID[b].tolist(), "komponen": COMPONENTS, "uji_test": res}
    return out


def part_b():
    rec = joblib.load(ART_DIR / "recommender.joblib")
    items = rec.items_df
    R = rec.R.tocsr()
    n_played = np.diff(R.indptr)
    users = np.where(n_played >= 5)[0]
    # keanggotaan tag/genre per game (huruf kecil), untuk pencocokan tag eksak
    mem = {}
    for i, (t, g) in enumerate(zip(items["steamspy_tags"].fillna(""), items["genres"].fillna(""))):
        for tg in set(x.strip().lower() for x in (t + ";" + g).split(";") if x.strip()):
            mem.setdefault(tg, np.zeros(len(items), dtype=bool))[i] = True
    pop_n = rec.pop / rec.pop.max()

    CW = np.round(np.arange(0, 1.01, 0.1), 1)
    res = {"cosine": np.zeros((len(users), len(CW), 2)), "eksak_x_populer": np.zeros((len(users), 3, 2))}
    for r_i, u in enumerate(users):
        games = R[u].indices
        cnt = {}
        for g in games:
            for tg in set(x.strip().lower() for x in (items["steamspy_tags"].iloc[g] + ";" + items["genres"].iloc[g]).split(";") if x.strip()):
                cnt[tg] = cnt.get(tg, 0) + 1
        tags = [t for t, _ in sorted(cnt.items(), key=lambda x: (-x[1], x[0])) if t in mem][:3]
        test = set(int(g) for g in games)
        # cosine penuh
        q = rec.vec.transform([" ".join(tags)])
        tag_n = cosine_similarity(q, rec.X).ravel(); tag_n = tag_n / tag_n.max() if tag_n.max() > 0 else tag_n
        sc = np.vstack([cw * tag_n + (1 - cw) * pop_n for cw in CW])
        tops = top_k_rows(sc)
        for j, t in enumerate(tops):
            res["cosine"][r_i, j] = metrics(t[sc[j, t] > 0], test)
        # eksak: pop * (a + frac tag cocok)
        frac = np.mean([mem[t] for t in tags], axis=0) if tags else np.zeros(len(items))
        sc2 = np.vstack([pop_n * (a + frac) for a in (0.0, 0.1, 0.3)])
        tops2 = top_k_rows(sc2)
        for j, t in enumerate(tops2):
            res["eksak_x_populer"][r_i, j] = metrics(t[sc2[j, t] > 0], test)
    print(f"\n=== B. Cold start dari 3 tag pilihan (simulasi, {len(users)} user dengan >= 5 game) ===")
    print("Skor = cw*kecocokan_tag(cosine) + (1-cw)*popularitas   |   NDCG@10 [CI95]   HitRate@10")
    outb = {}
    for j, cw in enumerate(CW):
        m_, h_ = boot_ci(res["cosine"][:, j, 0])
        print(f"  cw={cw:.1f}  {m_:.4f} ± {h_:.4f}   {res['cosine'][:, j, 1].mean():.3f}" + ("   (= populer saja)" if cw == 0 else "   (= tag saja)" if cw == 1 else ""))
        outb[f"cosine_cw_{cw:.1f}"] = [round(m_, 4), round(float(res['cosine'][:, j, 1].mean()), 4)]
    for j, a in enumerate((0.0, 0.1, 0.3)):
        m_, h_ = boot_ci(res["eksak_x_populer"][:, j, 0])
        print(f"  populer x (a={a} + porsi tag cocok)  {m_:.4f} ± {h_:.4f}   {res['eksak_x_populer'][:, j, 1].mean():.3f}")
        outb[f"eksak_x_populer_a_{a}"] = [round(m_, 4), round(float(res['eksak_x_populer'][:, j, 1].mean()), 4)]
    return outb


if __name__ == "__main__":
    a = part_a()
    b = part_b()
    (ART_DIR / "route_eval.json").write_text(json.dumps({"A_jalur_per_jumlah_game": a, "B_cold_start_preferensi": b}, indent=2), encoding="utf-8")
    print("\nTersimpan:", ART_DIR / "route_eval.json")
