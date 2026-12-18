"""Uji lapisan GenAI + pipeline, 100% offline (klien Gemini palsu; tidak ada panggilan jaringan / kunci API).

    python tests/check_genai_pipeline.py
"""
import itertools
import json
import re
import sys
import tempfile
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steam_ai.genai import DiskCache, GeminiClient, build_prompt  # noqa: E402
from steam_ai.paths import ART_DIR                                  # noqa: E402
from steam_ai.pipeline import Pipeline                              # noqa: E402
from steam_ai.rag import RagIndex                                   # noqa: E402
from steam_ai.sentiment import SentimentStore                       # noqa: E402

RESULTS = []


def check(nama, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'GAGAL'} {nama}" + (f"  [{detail}]" if detail and not cond else ""))


def valid_reply(prompt, extra=None):
    ids = [int(x) for x in re.findall(r"appid=(\d+)", prompt)]
    recs = [{"appid": i, "alasan": f"alasan {i}", "catatan_risiko": ""} for i in ids]
    if extra:
        recs.append(extra)
    return json.dumps({"ringkasan": "Ringkasan uji.", "rekomendasi": recs, "catatan_data": ""})


class Fake:
    """Klien palsu: `script` = daftar balasan (str | Exception | callable(prompt)); balasan terakhir diulang."""
    available = True

    def __init__(self, *script):
        self.script, self.calls, self.prompts = list(script), 0, []

    def generate(self, system, prompt, max_tokens=1400):
        self.calls += 1
        self.prompts.append(prompt)
        r = self.script[min(self.calls - 1, len(self.script) - 1)]
        if callable(r):
            r = r(prompt)
        if isinstance(r, Exception):
            raise r
        return r, "fake-model"


def main():
    rec = joblib.load(ART_DIR / "recommender.joblib")
    store, rag = SentimentStore.load(), RagIndex.load()
    tmp = Path(tempfile.mkdtemp())
    counter = itertools.count()

    def mk(client, version="v-test", cache=True):
        n = next(counter)                       # folder cache unik per pipeline (id() objek bisa terpakai ulang)
        return Pipeline(rec, store, rag, client, DiskCache(tmp / f"c_{n}") if cache else None, version)

    U = 151603712

    # 1. balasan valid -> gemini; panggilan kedua kena cache
    f = Fake(valid_reply)
    p = mk(f)
    r1 = p.ask(user_id=U)
    r2 = p.ask(user_id=U)
    check("balasan valid -> sumber gemini, tiap kartu punya alasan", r1["sumber_ringkasan"] == "gemini" and all(k["alasan"] for k in r1["kartu"]))
    check("panggilan ke-2 kena cache (klien tidak dipanggil lagi)", r2["sumber_ringkasan"] == "cache" and f.calls == 1, f"calls={f.calls}")
    p_v2 = Pipeline(rec, store, rag, f, p.cache, "versi-lain")
    p_v2.ask(user_id=U)
    check("versi artefak berubah -> cache tidak dipakai", f.calls == 2, f"calls={f.calls}")

    # 2. JSON rusak dua kali -> fallback
    f = Fake("ini bukan json")
    r = mk(f).ask(user_id=U)
    check("JSON rusak 2x -> fallback templat, tetap ada 10 kartu", r["sumber_ringkasan"] == "fallback" and f.calls == 2 and len(r["kartu"]) == 10)

    # 3. appid asing di percobaan pertama, benar di percobaan kedua
    bad = lambda pr: valid_reply(pr, {"appid": 999999999, "alasan": "game karangan", "catatan_risiko": ""})  # noqa: E731
    f = Fake(bad, valid_reply)
    r = mk(f).ask(user_id=U)
    check("appid di luar daftar ditolak, lalu ulang berhasil", r["sumber_ringkasan"] == "gemini" and f.calls == 2)
    f = Fake(bad)
    r = mk(f).ask(user_id=U)
    check("appid asing terus-menerus -> fallback (LLM tidak bisa menambah game)", r["sumber_ringkasan"] == "fallback" and 999999999 not in [k["appid"] for k in r["kartu"]])

    # 4. jaringan gagal / tanpa kunci / tanpa klien
    f = Fake(RuntimeError("jaringan putus"))
    r = mk(f).ask(user_id=U)
    check("jaringan gagal -> fallback tanpa error", r["sumber_ringkasan"] == "fallback" and len(r["kartu"]) == 10 and f.calls == 1)
    r = mk(GeminiClient(api_key="")).ask(user_id=U)
    check("tanpa kunci API -> fallback", r["sumber_ringkasan"] == "fallback")
    r = mk(None).ask(user_id=U)
    check("tanpa klien -> fallback", r["sumber_ringkasan"] == "fallback")
    check("kunci placeholder dari .env.example dianggap belum diisi (tanpa panggilan jaringan)",
          not GeminiClient(api_key="your_gemini_api_key_here").available and not GeminiClient(api_key="  ").available)
    check("kunci API tidak muncul di repr klien", "rahasia123" not in repr(GeminiClient(api_key="rahasia123")))

    # 5. balasan dalam blok kode ```json diterima
    f = Fake(lambda pr: "```json\n" + valid_reply(pr) + "\n```")
    r = mk(f).ask(user_id=U)
    check("balasan berpagar ```json tetap diterima", r["sumber_ringkasan"] == "gemini")

    # 6. isi prompt: hanya data kartu, ada aturan, ukuran terkendali
    f = Fake(valid_reply)
    p = mk(f, cache=False)
    r = p.ask(user_id=U)
    prompt = f.prompts[0]
    pool = p.rec.recommend(U, 30)
    di_luar = [n for n in pool["name"].tolist() if n not in [k["name"] for k in r["kartu"]]]
    check("prompt memuat semua game final dan dasar rekomendasi", all(k["name"] in prompt for k in r["kartu"]) and "DASAR:" in prompt)
    check("prompt TIDAK memuat game kandidat yang tidak lolos top-10", di_luar and not any(n in prompt for n in di_luar[:5]), str(di_luar[:3]))
    # ~1.500 karakter/game x 10 game = sekitar 4-5 ribu token: masih ringan untuk model flash
    check("ukuran prompt terkendali (<= 16.000 karakter)", len(prompt) <= 16000, str(len(prompt)))
    riwayat = p.rec.played_games(U, 5)
    check("prompt memuat PROFIL (nama game yang dimainkan) agar alasan personal", "PROFIL:" in prompt and riwayat[0] in prompt)
    check("prompt TIDAK memuat User ID (privasi)", str(U) not in prompt)
    r_t = mk(Fake(valid_reply), cache=False)
    r_t.ask(tags=["Co-op"], favorit=["Portal 2"])
    check("cold start: prompt memuat tag pilihan & game favorit", "tag pilihan: Co-op" in r_t.client.prompts[0] and "game favorit: Portal 2" in r_t.client.prompts[0])
    check("kutipan dipangkas maks. 2 positif + 2 negatif per game", all(len(k["kutipan_pos"]) <= 2 and len(k["kutipan_neg"]) <= 2 for k in r["kartu"]))

    # 7. urutan tidak dipengaruhi LLM
    a = [k["appid"] for k in mk(Fake(valid_reply), cache=False).ask(user_id=U, use_llm=True)["kartu"]]
    b = [k["appid"] for k in mk(None, cache=False).ask(user_id=U, use_llm=False)["kartu"]]
    check("urutan kartu sama dengan/ tanpa LLM", a == b)

    # 8. tiga jalur
    r_h = mk(Fake(valid_reply), cache=False).ask(user_id=U)
    r_l = mk(Fake(valid_reply), cache=False).ask(user_id=144736)
    r_c = mk(Fake(valid_reply), cache=False).ask(tags=["Co-op", "Survival", "tag ngawur"])
    r_p = mk(Fake(valid_reply), cache=False).ask()
    check("jalur hybrid / light / cold_preferensi / cold_populer", (r_h["jalur"], r_l["jalur"], r_c["jalur"], r_p["jalur"]) == ("hybrid", "light", "cold_preferensi", "cold_populer"),
          str((r_h["jalur"], r_l["jalur"], r_c["jalur"], r_p["jalur"])))
    check("tiap jalur menghasilkan 10 kartu berperingkat 1..10", all([k["rank_after"] for k in r["kartu"]] == list(range(1, 11)) for r in (r_h, r_l, r_c, r_p)))
    check("tag tak dikenal dilaporkan di peringatan", r_c["peringatan"] == ["tag ngawur"])
    check("user dengan riwayat memuat riwayat & pemain serupa", len(r_h["user"]["riwayat"]) > 0 and len(r_h["user"]["pemain_serupa"]) == 3)
    # game High Risk di ML top-5 harus tersingkir dari top-5 final (penalti 0,22), meski kolam kandidat 30
    pool30 = rec.recommend(U, 30)
    hr_top5 = [int(a) for a in pool30["appid"].head(5) if store.get(a)["refund_risk"] == "High Risk"]
    final5 = [k["appid"] for k in r_h["kartu"][:5]]
    check("game High Risk di ML top-5 tidak lolos ke top-5 final", len(hr_top5) > 0 and not set(hr_top5) & set(final5), str((hr_top5, final5)))
    # user 994489: top-10 memuat game di luar indeks RAG ("Final Dusk"); harus tetap dilayani tanpa spek/banner
    r_x = mk(Fake(valid_reply), cache=False).ask(user_id=994489)
    luar = [k for k in r_x["kartu"] if not rag.has(k["appid"])]
    check("game di luar indeks RAG tetap tampil, ditandai tanpa spek & kutipan",
          len(luar) > 0 and all(not k["spek_tersedia"] and k["spek_pc"] == "Spesifikasi PC tidak tersedia di katalog." and not k["kutipan_pos"] for k in luar))
    check("user tak dikenal -> KeyError jelas", _raises(lambda: mk(None).ask(user_id=1)))

    # 9. build_prompt sendiri
    check("build_prompt menandai game tanpa ulasan terbaru", "tanpa ulasan terbaru" in build_prompt("x", "hybrid", [dict(r_p["kartu"][0], sumber_sentimen="historis")]))

    ok = all(RESULTS)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} lolos" + ("  -> SEMUA OK" if ok else "  -> ADA YANG GAGAL"))
    sys.exit(0 if ok else 1)


def _raises(fn):
    try:
        fn()
    except KeyError:
        return True
    return False


if __name__ == "__main__":
    main()
