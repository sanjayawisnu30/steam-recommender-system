"""Uji konsistensi: hasil modul `steam_ai.recommender` harus sama dengan keluaran tersimpan
di notebook Recommender_System2.ipynb (bagian 8, 4 contoh). Jalankan:

    python tests/check_recommender_vs_notebook.py
"""
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steam_ai.paths import ART_DIR  # noqa: E402

# (nama game, skor) top-5 dari keluaran notebook
EXPECTED = {
    "user 151603712 (riwayat banyak)": [
        ("Counter-Strike: Global Offensive", 0.8193), ("Borderlands 2", 0.7610), ("Portal 2", 0.6817),
        ("Terraria", 0.6504), ("Sid Meier's Civilization", 0.6308)],
    "user 144736 (1 game, bobot hybrid)": [
        ("Counter-Strike: Condition Zero", 0.6954), ("Counter-Strike: Global Offensive", 0.5583),
        ("Dota 2", 0.5144), ("Counter-Strike: Source", 0.4085), ("Deathmatch Classic", 0.3679)],
    "cold start favorit": [
        ("Team Fortress 2", 0.9056), ("Counter-Strike: Global Offensive", 0.7892), ("Left 4 Dead", 0.6090),
        ("Borderlands 2", 0.5922), ("Portal", 0.5864)],
    "cold start kosong": [
        ("Dota 2", 1.0), ("Team Fortress 2", 0.4799), ("Counter-Strike: Global Offensive", 0.2844),
        ("Unturned", 0.2208), ("Left 4 Dead 2", 0.1655)],
}


def main():
    rec = joblib.load(ART_DIR / "recommender.joblib")
    got = {
        "user 151603712 (riwayat banyak)": rec.recommend(151603712, 10),
        # jalur "light" kini memakai bobot sendiri (Fase 2), jadi kesamaan dengan notebook diuji pada bobot hybrid
        "user 144736 (1 game, bobot hybrid)": rec._to_frame(*rec.rank_vector(
            rec.R[rec.user_row[144736]].toarray().ravel(), self_idx=rec.user_row[144736], top_n=10)),
        "cold start favorit": rec.recommend_from_games(["Dota 2", "Portal 2", "Left 4 Dead 2", "nama game ngawur"], 10),
        "cold start kosong": rec.recommend_from_games([], 5),
    }
    ok = True
    for key, exp in EXPECTED.items():
        df = got[key]
        for i, (nm, sc) in enumerate(exp):
            name_ok = df["name"].iloc[i].startswith(nm.split("�")[0][:20]) or nm in df["name"].iloc[i]
            score_ok = abs(df["ml_score"].iloc[i] - sc) < 1e-4
            if not (name_ok and score_ok):
                ok = False
                print(f"BEDA [{key}] #{i+1}: notebook=({nm}, {sc}) modul=({df['name'].iloc[i]}, {df['ml_score'].iloc[i]})")
        print(f"{'OK  ' if ok else '....'} {key}")
    # routing & jalur light (Fase 2)
    r1 = rec.recommend(144736, 10)
    routing_ok = (r1.attrs["jalur"] == "light" and rec.route(0) == "cold" and rec.route(2) == "light"
                  and rec.route(3) == "hybrid" and rec.recommend(151603712, 3).attrs["jalur"] == "hybrid")
    print(f"{'OK  ' if routing_ok else 'GAGAL'} routing (cold/light/hybrid); user 1 game -> light")

    # cold start dari tag: hasil terisi, tag tak dikenal dilaporkan, tag kosong jatuh ke populer
    pref = rec.recommend_from_preferences(["Co-op", "Survival", "tag ngawur"], top_n=10)
    pref_ok = (len(pref) == 10 and pref.attrs["tag_tak_dikenal"] == ["tag ngawur"]
               and rec.recommend_from_preferences([], top_n=5)["name"].iloc[0] == "Dota 2")
    print(f"{'OK  ' if pref_ok else 'GAGAL'} cold start dari tag")
    ok = ok and routing_ok and pref_ok

    print("\nSEMUA SAMA DENGAN NOTEBOOK" if ok else "\nADA PERBEDAAN")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
