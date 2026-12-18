"""Bangun recommender dari dataset/ dan simpan ke artifacts/recommender.joblib.

Jalankan dari root proyek:  python scripts/02_build_recommender.py
"""
import sys
import time
from pathlib import Path

import joblib
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steam_ai.data import build_tables          # noqa: E402
from steam_ai.paths import ART_DIR              # noqa: E402
from steam_ai.recommender import Recommender    # noqa: E402


def main():
    t0 = time.time()
    items_df, inter, all_users = build_tables()
    R = csr_matrix((inter["hours_played_log"], (inter["u"], inter["item"])), shape=(len(all_users), len(items_df)))
    rec = Recommender(items_df, R, all_users)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    out = ART_DIR / "recommender.joblib"
    joblib.dump(rec, out, compress=3)
    print(f"User: {len(all_users):,} | Game: {len(items_df):,} | Interaksi: {len(inter):,}")
    print(f"Tersimpan: {out} ({out.stat().st_size / 1e6:.1f} MB) dalam {time.time() - t0:.1f} detik")


if __name__ == "__main__":
    main()
