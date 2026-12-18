"""Ekspor tabel hasil evaluasi dari notebook Recommender_System2.ipynb ke artifacts/recommender_report.json,
agar halaman "Recommender" di aplikasi menampilkan angka yang SAMA dengan notebook (tanpa menghitung ulang).

Yang diambil: tabel akhir data test (K=5 dan K=10, 1.506 user) dan tabel perbaikan hybrid bertahap (validation),
dibaca dari keluaran tersimpan di notebook. Jalankan setelah notebook itu pernah dijalankan:

    python scripts/05_export_report.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "Recommender_System2.ipynb"
OUT = ROOT / "artifacts" / "recommender_report.json"

CI = r"(\d\.\d{3}) \+/- (\d\.\d{3})"
ROW = re.compile(rf"^(?P<name>.+?)\s+{CI}\s+{CI}\s+{CI}\s+{CI}\s+(?P<cov>[\d.]+)%\s+(?P<isi>[\d.]+)\s*$")


def cell_text(cell) -> str:
    parts = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            parts.append("".join(o["text"]))
        elif "data" in o and "text/plain" in o["data"]:
            parts.append("".join(o["data"]["text/plain"]))
    return "\n".join(parts)


def parse_rows(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        m = ROW.match(line.rstrip())
        if not m:
            continue
        g = m.groups()
        # g: name, (p, p_ci), (r, r_ci), (h, h_ci), (n, n_ci), cov, isi
        rows.append({
            "model": g[0].strip(),
            "precision": float(g[1]), "precision_ci": float(g[2]),
            "recall": float(g[3]), "recall_ci": float(g[4]),
            "hitrate": float(g[5]), "hitrate_ci": float(g[6]),
            "ndcg": float(g[7]), "ndcg_ci": float(g[8]),
            "coverage_pct": float(m.group("cov")), "isi_daftar": float(m.group("isi")),
        })
    return rows


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    final, steps = {}, []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "final_models = {" in src:
            txt = cell_text(c)
            for k, block in zip(re.findall(r"=== K = (\d+)", txt), re.split(r"=== K = \d+[^\n]*\n", txt)[1:]):
                final[k] = parse_rows(block)
        elif "steps = {" in src and "H5. Hybrid baru" in src:
            steps = parse_rows(cell_text(c))
    if not final.get("10") or not steps:
        sys.exit("Tabel evaluasi tidak ditemukan di keluaran notebook. Jalankan dulu notebooks/Recommender_System2.ipynb.")
    report = {
        "sumber": "notebooks/Recommender_System2.ipynb (keluaran tersimpan)",
        "n_user_test": 1506,
        "bobot_hybrid": {"Popularitas": 0.2, "Content-based": 0.2, "User-based CF": 0.2, "Item-based CF": 0.4},
        "k_tetangga": 1000,
        "final_test": final,
        "langkah_hybrid_validation": steps,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Tersimpan: {OUT} | K=5: {len(final.get('5', []))} model, K=10: {len(final['10'])} model, langkah hybrid: {len(steps)}")


if __name__ == "__main__":
    main()
