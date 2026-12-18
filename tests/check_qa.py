"""Uji Tanya Jawab, 100% offline (klien Gemini palsu; tidak ada panggilan jaringan / kunci API).

    python tests/check_qa.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steam_ai.genai import DiskCache, build_prompt_qa, parse_and_validate_qa  # noqa: E402
from steam_ai.pipeline import Pipeline                                         # noqa: E402
from steam_ai.rag import RagIndex, expand_query                                # noqa: E402
import joblib                                                                  # noqa: E402
from steam_ai.paths import ART_DIR                                             # noqa: E402
from steam_ai.sentiment import SentimentStore                                  # noqa: E402

RESULTS = []


def check(nama, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'GAGAL'} {nama}" + (f"  [{detail}]" if detail and not cond else ""))


class Fake:
    available = True

    def __init__(self, *script):
        self.script, self.calls, self.prompts = list(script), 0, []

    def generate(self, system, prompt, max_tokens=1400):
        self.calls += 1
        self.prompts.append(prompt)
        r = self.script[min(self.calls - 1, len(self.script) - 1)]
        r = r(prompt) if callable(r) else r
        if isinstance(r, Exception):
            raise r
        return r, "fake-model"


def jawab_valid(extra_ref=None):
    def f(prompt):
        import re
        ids = [int(x) for x in re.findall(r"\[appid=(\d+)\]", prompt)][:2]
        if extra_ref:
            ids.append(extra_ref)
        return json.dumps({"jawaban": "Jawaban uji.", "game_dirujuk": ids, "info_tidak_tersedia": ""})
    return f


def main():
    rag = RagIndex.load()
    rec = joblib.load(ART_DIR / "recommender.joblib")
    store = SentimentStore.load()
    tmp = Path(tempfile.mkdtemp())
    n = iter(range(10_000))

    def mk(client, cache=True):
        return Pipeline(rec, store, rag, client, DiskCache(tmp / f"c{next(n)}") if cache else None, "v-test")

    # --- perluasan kueri & pencarian
    e = expand_query("game kooperatif teka-teki yang lucu dan ringan untuk laptop")
    check("perluasan: teka-teki -> puzzle, kooperatif -> cooperative", "puzzle" in e and "cooperative" in e, e)
    check("perluasan: laptop/ram TIDAK menjadi 'minimum requirements' (tidak diskriminatif)", "minimum" not in expand_query("laptop ram 4gb"), expand_query("laptop ram 4gb"))
    check("kueri Inggris tetap utuh", "puzzle" in expand_query("cooperative puzzle game") and "cooperative" in expand_query("cooperative puzzle game"))
    top = rag.search("game bertahan hidup bareng teman", 5)
    tags = [str(rag.docs.iloc[rag.pos[int(a)]]["steamspy_tags"]).lower() for a in top["appid"]]
    check("pencarian 'bertahan hidup bareng teman' -> hasil teratas bertag survival, sisanya co-op/multiplayer (separuh kueri lain)",
          "survival" in tags[0] and sum("survival" in t for t in tags) >= 2 and all(("co-op" in t or "multiplayer" in t) for t in tags), str(tags))
    top = rag.search("game horor seram main sendiri", 5)
    check("pencarian 'horor' -> mayoritas bertag horror", sum("horror" in str(rag.docs.iloc[rag.pos[int(a)]]["steamspy_tags"]).lower() for a in top["appid"]) >= 3)

    # --- validasi jawaban
    ok = parse_and_validate_qa('{"jawaban":"x","game_dirujuk":[1,2],"info_tidak_tersedia":""}', {1, 2, 3})
    check("validasi: JSON benar diterima", ok and ok["game_dirujuk"] == [1, 2])
    check("validasi: appid di luar DATA ditolak", parse_and_validate_qa('{"jawaban":"x","game_dirujuk":[9]}', {1, 2}) is None)
    check("validasi: JSON rusak / jawaban kosong ditolak", parse_and_validate_qa("bukan json", {1}) is None and parse_and_validate_qa('{"jawaban":" "}', {1}) is None)
    check("validasi: pagar ```json diterima", parse_and_validate_qa('```json\n{"jawaban":"x","game_dirujuk":[]}\n```', {1}) is not None)

    # --- cakupan katalog
    f = Fake(jawab_valid())
    p = mk(f)
    r = p.ask_question("Game kooperatif teka-teki yang lucu", use_llm=True)
    check("katalog: 5 game konteks dari RAG, jawaban dari klien", r["cakupan"] == "katalog" and len(r["game_konteks"]) == 5 and r["sumber"] == "gemini")
    check("katalog: nama game yang dirujuk berasal dari konteks", set(r["nama_dirujuk"]) <= {g["name"] for g in r["game_konteks"]} and len(r["nama_dirujuk"]) == 2)
    r2 = p.ask_question("Game kooperatif teka-teki yang lucu", use_llm=True)
    check("pertanyaan yang sama kena cache (klien tidak dipanggil lagi)", r2["sumber"] == "cache" and f.calls == 1, f"calls={f.calls}")

    # --- cakupan rekomendasi: hanya kartu yang diberikan
    pipe = mk(Fake(jawab_valid()), cache=False)
    kartu = pipe.ask(user_id=151603712, use_llm=False)["kartu"]
    r = pipe.ask_question("Bandingkan dua teratas", kartu=kartu)
    check("rekomendasi: konteks = tepat 10 kartu yang diberikan", r["cakupan"] == "rekomendasi" and [g["appid"] for g in r["game_konteks"]] == [k["appid"] for k in kartu])
    prompt = pipe.client.prompts[0]
    luar = [g for g in rec.recommend(151603712, 30)["name"] if g not in [k["name"] for k in kartu]][:5]
    check("prompt TIDAK memuat game di luar 10 kartu", not any(x in prompt for x in luar), str(luar))
    check("prompt memuat pertanyaan dan semua game konteks", "Bandingkan dua teratas" in prompt and all(k["name"] in prompt for k in kartu))
    check("ukuran prompt terkendali (<= 16.000 karakter)", len(prompt) <= 16000, str(len(prompt)))
    check("prompt tidak memuat User ID", "151603712" not in prompt)

    # --- pengaman: appid karangan, JSON rusak, jaringan, tanpa klien
    f = Fake(jawab_valid(extra_ref=999999999))
    r = mk(f).ask_question("x game", kartu=kartu)
    check("merujuk game di luar DATA -> ditolak 2x -> fallback", r["sumber"] == "fallback" and f.calls == 2)
    f = Fake("bukan json")
    check("JSON rusak -> fallback", mk(f).ask_question("x game", kartu=kartu)["sumber"] == "fallback" and f.calls == 2)
    f = Fake(RuntimeError("putus"))
    check("jaringan gagal -> fallback tanpa error", mk(f).ask_question("x game", kartu=kartu)["sumber"] == "fallback" and f.calls == 1)
    r = mk(None).ask_question("apa spek game ini?", kartu=kartu)
    check("tanpa klien: fallback menampilkan data game (spek), bukan teks karangan", r["sumber"] == "fallback" and "Spek:" in r["jawaban"] and kartu[0]["name"] in r["jawaban"])
    r = mk(None).ask_question("xyzqwerty", kartu=[])
    check("katalog tanpa klien tetap menjawab dengan data pencarian", r["sumber"] == "fallback" and len(r["game_konteks"]) == 5)

    ok = all(RESULTS)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} lolos" + ("  -> SEMUA OK" if ok else "  -> ADA YANG GAGAL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
