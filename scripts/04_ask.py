"""Coba pipeline end-to-end dari terminal.

    python scripts/04_ask.py --user 151603712
    python scripts/04_ask.py --tags "Co-op,Survival" --favorit "Portal 2"
    python scripts/04_ask.py                       # user baru tanpa informasi -> populer
Tambahkan --tanpa-llm untuk melewati GenAI. Tanpa GEMINI_API_KEY (di lingkungan / .env) ringkasan memakai templat.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steam_ai.pipeline import Pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int)
    ap.add_argument("--tags", default="")
    ap.add_argument("--favorit", default="")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--tanpa-llm", action="store_true")
    a = ap.parse_args()

    p = Pipeline.load()
    print("Gemini:", "kunci terisi" if p.client.available else "tanpa kunci valid-format (kosong/placeholder) -> mode templat")
    h = p.ask(user_id=a.user, tags=[t for t in a.tags.split(",") if t.strip()],
              favorit=[g for g in a.favorit.split(";") if g.strip()] or [x for x in a.favorit.split(",") if x.strip()],
              top_n=a.top, use_llm=not a.tanpa_llm)
    print(f"\nJalur: {h['jalur']} | dasar: {h['basis']} | ringkasan: {h['sumber_ringkasan']}"
          f"{' (' + h['model'] + ')' if h['model'] else ''} | {h['detik']} dtk")
    if h["user"]:
        print("Riwayat:", h["user"]["riwayat"], "| game:", h["user"]["n_game"])
    if h["peringatan"]:
        print("Peringatan:", h["peringatan"])
    print("\n" + h["ringkasan"])
    if h["catatan_data"]:
        print("Catatan data:", h["catatan_data"])
    print()
    for k in h["kartu"]:
        geser = k["rank_before"] - k["rank_after"]
        print(f"#{k['rank_after']:>2} {k['name'][:42]:42s} ML {k['ml_score']:.2f} | sentimen {k['dl_sentiment_score']*100:3.0f}% | {k['refund_risk']:15s} | "
              f"{'=' if geser == 0 else ('+' if geser > 0 else '')}{'' if geser == 0 else geser}")
        print(f"      {k['alasan']} {k['catatan_risiko']}".rstrip())


if __name__ == "__main__":
    main()
