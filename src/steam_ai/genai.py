"""Lapisan GenAI: menulis ringkasan dan alasan rekomendasi dari DATA TERBATAS (RAG), dengan pengaman.

Kontrak:
  - LLM TIDAK menentukan game maupun urutannya; ia hanya menjelaskan daftar final yang diberikan.
  - Keluaran wajib JSON: {"ringkasan", "tema", "sorotan", "rekomendasi": [{"appid","alasan","catatan_risiko"}], "catatan_data"}.
    "tema" dan "sorotan" opsional; appid di "sorotan" juga wajib ada di daftar masukan.
  - Setiap appid di keluaran harus ada di daftar masukan; yang tidak ada -> ditolak.
  - Ada cache disk (kunci: masukan + jalur + versi artefak + versi prompt), dan fallback templat statis bila
    tidak ada kunci API, jaringan gagal, atau JSON tidak valid setelah satu kali ulang.
Pemanggilan Gemini (Interactions API, urutan model cadangan, ekstraksi teks) dipindahkan dari notebook GenAI.
Kunci API hanya dibaca dari lingkungan/.env dan tidak pernah dicetak atau disimpan.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import requests

from .paths import ART_DIR, ROOT

PROMPT_VERSION = "v3"   # v3: keluaran memuat tema + sorotan (paling cocok / paling ringan / perlu hati-hati); v2: PROFIL user tanpa User ID
PLACEHOLDER_KEY = "your_gemini_api_key_here"   # nilai contoh di .env.example: dianggap belum diisi
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen")   # urutan cadangan, seperti di notebook
API_REVISION = "2026-05-20"

ATURAN = """Kamu adalah Steam Game Advisor: asisten yang MENJELASKAN daftar rekomendasi game Steam yang sudah final.
Aturan wajib:
1. Gunakan Bahasa Indonesia yang ramah, ringkas, dan mudah dipahami.
2. Gunakan HANYA data pada bagian DATA. Jangan menambah, mengganti, atau mengubah urutan game.
3. Bila suatu informasi tidak ada di DATA, tulis "tidak tersedia" dan jangan menebak. Jangan mengarang angka, FPS, harga, atau fakta lain.
4. Bila game berstatus High Risk / Medium Risk atau turun peringkat, jelaskan jujur lewat kutipan keluhan pemain di DATA.
5. Sebutkan dasar rekomendasi persis seperti pada baris DASAR.
5b. Bila ada baris PROFIL, hubungkan alasan dengan profil itu (mis. "karena kamu sering memainkan X"), tetapi jangan menambah fakta tentang user di luar baris tersebut.
6. Gaya "ringkasan": 3-4 kalimat. Mulai langsung dari pola yang terlihat pada daftar (genre dominan, kecocokan dengan PROFIL, soal risiko), bukan dari kalimat pembuka umum seperti "Berikut adalah". Sebut minimal dua nama game dan satu fakta konkret dari DATA (genre, sentimen, status risiko, atau spesifikasi). Tanpa kata promosi berlebihan.
7. "tema": 2-4 frasa pendek (maksimal 3 kata) yang merangkum genre/tag pada DATA.
8. "sorotan": "paling_cocok" = game yang paling pas dengan DASAR/PROFIL; "paling_ringan" = game dengan spek PC paling rendah menurut baris spek PC (null bila tidak bisa ditentukan dari DATA); "perlu_hati_hati" = game High/Medium Risk atau yang turun peringkat (null bila tidak ada). Tiap sorotan berisi appid dari DATA dan alasan 1 kalimat.
9. Keluarkan HANYA satu objek JSON valid (tanpa teks lain, tanpa blok kode) dengan bentuk:
{"ringkasan": "...", "tema": ["..."], "sorotan": {"paling_cocok": {"appid": <angka>, "alasan": "..."}, "paling_ringan": {"appid": <angka>, "alasan": "..."} atau null, "perlu_hati_hati": {"appid": <angka>, "alasan": "..."} atau null}, "rekomendasi": [{"appid": <angka dari DATA>, "alasan": "1-2 kalimat", "catatan_risiko": "kosong bila tidak ada"}], "catatan_data": "data yang tidak tersedia, kosong bila tidak ada"}
"""


# ----------------------------------------------------------------------------- klien Gemini
def _load_key() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def _extract_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()
    parts: list[str] = []

    def walk(obj):
        if isinstance(obj, dict):
            t = obj.get("type")
            if t == "text" and isinstance(obj.get("text"), str):
                parts.append(obj["text"].strip()); return
            if t is None and isinstance(obj.get("text"), str):
                parts.append(obj["text"].strip()); return
            for k in ("outputs", "steps", "content", "parts", "response", "message"):
                if k in obj:
                    walk(obj[k])
        elif isinstance(obj, list):
            for e in obj:
                walk(e)

    walk(data)
    return "".join(p for p in parts if p).strip()


class GeminiClient:
    def __init__(self, api_key: str | None = None, models=MODELS, timeout: int = 30):
        self._key = (api_key if api_key is not None else _load_key()).strip()
        self.models, self.timeout = tuple(models), timeout

    def __repr__(self) -> str:                                  # jangan bocorkan kunci
        return f"GeminiClient(available={self.available}, models={self.models})"

    @property
    def available(self) -> bool:
        return bool(self._key) and self._key != PLACEHOLDER_KEY

    def generate(self, system: str, prompt: str, max_tokens: int = 1400) -> tuple[str, str]:
        """Kembalikan (teks, nama_model). Raise RuntimeError bila semua model gagal / tidak ada kunci."""
        if not self.available:
            raise RuntimeError("GEMINI_API_KEY belum diisi (kosong atau masih nilai contoh)")
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key, "Api-Revision": API_REVISION}
        errors = []
        for m in self.models:
            try:
                resp = requests.post(INTERACTIONS_URL, headers=headers, timeout=self.timeout, json={
                    "model": m, "system_instruction": system, "input": prompt,
                    "generation_config": {"temperature": 0.3, "max_output_tokens": max_tokens}})
                if resp.status_code == 200:
                    text = _extract_text(resp.json())
                    if text:
                        return text, m
                    errors.append(f"{m}: HTTP 200 tanpa teks")
                elif resp.status_code in (401, 403) or "API key not valid" in resp.text:
                    raise RuntimeError("API key ditolak oleh Google (tidak valid / tidak berhak); model cadangan tidak dicoba")
                else:
                    errors.append(f"{m}: HTTP {resp.status_code}: {resp.text[:200]}")
            except RuntimeError:
                raise
            except Exception as err:                              # noqa: BLE001 - jaringan/timeout/json
                errors.append(f"{m}: {type(err).__name__}")
        raise RuntimeError("; ".join(errors))


# ----------------------------------------------------------------------------- prompt
def build_prompt(basis: str, jalur: str, kartu: list[dict], profil: str | None = None) -> str:
    """Susun DATA dari kartu final (urutan sudah terkunci). Hanya berisi data yang boleh dipakai LLM."""
    lines = [f"DASAR: {basis}", f"JALUR: {jalur}"]
    if profil:
        lines.append(f"PROFIL: {profil}")
    lines.append("DATA (urutan final, jangan diubah):")
    for k in kartu:
        naik = k["rank_before"] - k["rank_after"]
        geser = "tetap" if naik == 0 else (f"naik {naik}" if naik > 0 else f"turun {-naik}")
        ulasan = (f"{k['n_recent_reviews']} ulasan terbaru" if k["sumber_sentimen"] == "DL"
                  else "tanpa ulasan terbaru (hanya data historis)")
        lines.append(
            f"[#{k['rank_after']} appid={k['appid']}] {k['name']} | ${k['price']:.2f} | {str(k.get('genres', '')).replace(';', ', ')} | skor ML {k['ml_score']:.2f} "
            f"({k['dorongan_utama']}) | sentimen {k['dl_sentiment_score'] * 100:.0f}% | risiko {k['refund_risk']} | "
            f"{ulasan} | posisi {geser}")
        lines.append(f"  deskripsi: {k['deskripsi'] or 'tidak tersedia'}")
        lines.append(f"  spek PC: {k['spek_pc']}")
        lines.append("  ulasan (+): " + (" | ".join(k["kutipan_pos"]) or "tidak tersedia"))
        lines.append("  ulasan (-): " + (" | ".join(k["kutipan_neg"]) or "tidak tersedia"))
    lines.append("Tulis JSON sesuai aturan.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- validasi
def parse_and_validate(text: str, allowed_appids: set[int]) -> dict | None:
    """Parse JSON keluaran LLM; None bila tidak valid atau memuat appid di luar daftar masukan."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    if not t.startswith("{"):
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        t = m.group(0)
    try:
        d = json.loads(t)
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("ringkasan"), str) or not d["ringkasan"].strip():
        return None
    recs = d.get("rekomendasi")
    if not isinstance(recs, list):
        return None
    alasan: dict[int, dict] = {}
    for r in recs:
        if not isinstance(r, dict):
            return None
        try:
            aid = int(r.get("appid"))
        except (TypeError, ValueError):
            return None
        if aid not in allowed_appids:                              # LLM tidak boleh menambah game
            return None
        alasan[aid] = {"alasan": str(r.get("alasan") or "").strip(), "catatan_risiko": str(r.get("catatan_risiko") or "").strip()}
    sorotan = _parse_sorotan(d.get("sorotan"), allowed_appids)
    if sorotan is None:
        return None
    tema = [str(t).strip() for t in d["tema"] if str(t).strip()][:4] if isinstance(d.get("tema"), list) else []
    return {"ringkasan": d["ringkasan"].strip(), "alasan": alasan, "catatan_data": str(d.get("catatan_data") or "").strip(),
            "tema": tema, "sorotan": sorotan}


SLOT_SOROTAN = ("paling_cocok", "paling_ringan", "perlu_hati_hati")


def _parse_sorotan(raw, allowed_appids: set[int]) -> dict | None:
    """{} bila tidak ada; None bila ada appid di luar daftar masukan (ditolak seperti `rekomendasi`)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        return None
    out = {}
    for slot in SLOT_SOROTAN:
        v = raw.get(slot)
        if v is None:
            continue
        if not isinstance(v, dict):
            return None
        try:
            aid = int(v.get("appid"))
        except (TypeError, ValueError):
            return None
        if aid not in allowed_appids:
            return None
        out[slot] = {"appid": aid, "alasan": str(v.get("alasan") or "").strip()}
    return out


# ----------------------------------------------------------------------------- fallback
def fallback(basis: str, kartu: list[dict], alasan_kosong: bool = True) -> dict:
    """Ringkasan templat statis dari data murni (tanpa LLM)."""
    top = ", ".join(k["name"] for k in kartu[:3])
    risk = [k["name"] for k in kartu if k["refund_risk"] in ("High Risk", "Medium Risk")]
    ringkasan = f"Ringkasan AI tidak tersedia. Rekomendasi {basis}. Teratas: {top}."
    if risk:
        ringkasan += " Perhatian: " + ", ".join(risk) + " memiliki ulasan terbaru yang berisiko."
    alasan = {}
    for k in kartu:
        a = f"Dorongan utama: {k['dorongan_utama']}; sentimen {k['dl_sentiment_score'] * 100:.0f}%."
        c = f"Status {k['refund_risk']}." if k["refund_risk"] in ("High Risk", "Medium Risk") else ""
        alasan[k["appid"]] = {"alasan": a, "catatan_risiko": c}
    tanpa = [k["name"] for k in kartu if k["sumber_sentimen"] != "DL"]
    hitung: dict[str, int] = {}
    for k in kartu:
        for g in str(k.get("genres", "")).split(";"):
            if g.strip():
                hitung[g.strip()] = hitung.get(g.strip(), 0) + 1
    tema = [g for g, _ in sorted(hitung.items(), key=lambda t: -t[1])[:3]]
    sorotan = {}
    if kartu:
        sorotan["paling_cocok"] = {"appid": kartu[0]["appid"], "alasan": f"Urutan teratas ({kartu[0]['dorongan_utama']})."}
    rk = next((k for k in kartu if k["refund_risk"] in ("High Risk", "Medium Risk")), None)
    if rk:
        sorotan["perlu_hati_hati"] = {"appid": rk["appid"], "alasan": f"Status {rk['refund_risk']} dari ulasan terbaru."}
    return {"ringkasan": ringkasan, "alasan": alasan, "tema": tema, "sorotan": sorotan,
            "catatan_data": ("Belum ada ulasan terbaru untuk: " + ", ".join(tanpa)) if tanpa else ""}


# ----------------------------------------------------------------------------- cache
class DiskCache:
    def __init__(self, folder: Path | None = None):
        # STEAM_AI_CACHE_DIR memungkinkan uji memakai folder sementara (tidak membaca cache jawaban asli)
        self.folder = Path(folder or os.environ.get("STEAM_AI_CACHE_DIR") or ART_DIR / "cache_genai")

    def _path(self, key: str) -> Path:
        return self.folder / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".json")

    def get(self, key: str):
        p = self._path(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                return None
        return None

    def put(self, key: str, value: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(key).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def artifact_version(art_dir: Path = ART_DIR) -> str:
    """Sidik jari artefak: bila model/indeks/sentimen dibangun ulang, cache otomatis tidak terpakai."""
    parts = []
    for n in ("recommender.joblib", "game_sentiment_summary.parquet", "rag_index.joblib"):
        p = art_dir / n
        parts.append(f"{n}:{p.stat().st_size}:{p.stat().st_mtime_ns}" if p.exists() else f"{n}:-")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- orkestrasi
def summarize(basis: str, jalur: str, kartu: list[dict], client: GeminiClient | None, cache: DiskCache | None,
              version: str = "", profil: str | None = None) -> dict:
    """Hasilkan {ringkasan, alasan{appid}, catatan_data, sumber, model}. Tidak pernah raise untuk kegagalan LLM."""
    prompt = build_prompt(basis, jalur, kartu, profil)
    key = hashlib.sha256(f"{PROMPT_VERSION}|{version}|{prompt}".encode("utf-8")).hexdigest()
    if cache is not None:
        hit = cache.get(key)
        if hit:
            hit["alasan"] = {int(k): v for k, v in hit["alasan"].items()}
            return {**hit, "sumber": "cache"}

    allowed = {int(k["appid"]) for k in kartu}
    if client is not None and client.available:
        for _ in range(2):                                           # satu kali ulang bila JSON rusak / appid asing
            try:
                text, model = client.generate(ATURAN, prompt)
            except Exception:                                        # noqa: BLE001 - jaringan/semua model gagal
                break
            ok = parse_and_validate(text, allowed)
            if ok:
                for k in kartu:                                      # appid yang tidak dibahas LLM diisi templat
                    ok["alasan"].setdefault(k["appid"], fallback(basis, [k])["alasan"][k["appid"]])
                res = {**ok, "model": model}
                if cache is not None:
                    cache.put(key, {**res, "alasan": {str(a): v for a, v in res["alasan"].items()}})
                return {**res, "sumber": "gemini"}
    return {**fallback(basis, kartu), "sumber": "fallback", "model": None}


# ============================================================================= Tanya Jawab (satu putaran, berbasis data)
ATURAN_QA = """Kamu adalah Steam Game Advisor yang MENJAWAB pertanyaan user tentang game, hanya dari bagian DATA.
Aturan wajib:
1. Gunakan Bahasa Indonesia yang ramah, ringkas, dan mudah dipahami.
2. Gunakan HANYA data pada bagian DATA. Jangan menambah game, harga, spesifikasi, angka, atau fakta lain dari ingatanmu.
3. Bila jawabannya tidak ada di DATA (misalnya FPS pada GPU tertentu, harga di toko lain, atau game yang tidak tercantum), katakan terus terang bahwa datanya tidak tersedia. Jangan menebak atau memperkirakan.
4. Bila membahas game berstatus High Risk / Medium Risk, jelaskan jujur memakai kutipan keluhan pemain di DATA.
5. Untuk pertanyaan spesifikasi, kutip persis dari baris "spek PC" di DATA.
6. Keluarkan HANYA satu objek JSON valid (tanpa teks lain, tanpa blok kode) dengan bentuk:
{"jawaban": "jawaban lengkap", "game_dirujuk": [<appid dari DATA yang kamu bahas>], "info_tidak_tersedia": "bagian pertanyaan yang tidak bisa dijawab dari DATA, kosong bila semua terjawab"}
"""


def _game_block(k: dict) -> list[str]:
    ulasan = (f"{k['n_recent_reviews']} ulasan terbaru" if k.get("sumber_sentimen") == "DL"
              else "tanpa ulasan terbaru (hanya data historis)")
    return [
        f"[appid={k['appid']}] {k['name']} | ${float(k['price']):.2f} | {str(k.get('genres', '')).replace(';', ', ')} | "
        f"sentimen {k['dl_sentiment_score'] * 100:.0f}% | risiko {k['refund_risk']} | {ulasan}",
        f"  deskripsi: {k.get('deskripsi') or 'tidak tersedia'}",
        f"  spek PC: {k.get('spek_pc') or 'tidak tersedia'}",
        "  ulasan (+): " + (" | ".join(k.get("kutipan_pos", [])) or "tidak tersedia"),
        "  ulasan (-): " + (" | ".join(k.get("kutipan_neg", [])) or "tidak tersedia"),
    ]


def build_prompt_qa(question: str, games: list[dict], profil: str | None = None) -> str:
    lines = []
    if profil:
        lines.append(f"PROFIL: {profil}")
    lines.append("DATA (hanya game berikut yang boleh dibahas):")
    for k in games:
        lines += _game_block(k)
    lines.append(f"PERTANYAAN USER: {question.strip()}")
    lines.append("Jawab dalam JSON sesuai aturan.")
    return "\n".join(lines)


def parse_and_validate_qa(text: str, allowed_appids: set[int]) -> dict | None:
    """Jawaban valid bila JSON, `jawaban` berisi teks, dan setiap appid di `game_dirujuk` ada di DATA."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    if not t.startswith("{"):
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        t = m.group(0)
    try:
        d = json.loads(t)
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("jawaban"), str) or not d["jawaban"].strip():
        return None
    refs = d.get("game_dirujuk", [])
    if not isinstance(refs, list):
        return None
    ids = []
    for r in refs:
        try:
            a = int(r)
        except (TypeError, ValueError):
            return None
        if a not in allowed_appids:                                # tidak boleh merujuk game di luar DATA
            return None
        ids.append(a)
    return {"jawaban": d["jawaban"].strip(), "game_dirujuk": ids, "info_tidak_tersedia": str(d.get("info_tidak_tersedia") or "").strip()}


def fallback_qa(games: list[dict]) -> dict:
    """Tanpa LLM: tampilkan data game yang paling relevan apa adanya (tidak ada teks karangan)."""
    if not games:
        return {"jawaban": "Jawaban AI tidak tersedia dan tidak ada game yang cocok dengan pertanyaanmu di data.",
                "game_dirujuk": [], "info_tidak_tersedia": ""}
    baris = [f"- {g['name']} ({g['refund_risk']}, sentimen {g['dl_sentiment_score'] * 100:.0f}%). Spek: {g.get('spek_pc') or 'tidak tersedia'}"
             for g in games[:5]]
    return {"jawaban": "Jawaban AI tidak tersedia. Game yang paling relevan dengan pertanyaanmu beserta datanya:\n" + "\n".join(baris),
            "game_dirujuk": [int(g["appid"]) for g in games[:5]], "info_tidak_tersedia": ""}


def answer(question: str, games: list[dict], client: "GeminiClient | None", cache: "DiskCache | None",
           version: str = "", profil: str | None = None) -> dict:
    """Jawab satu pertanyaan dari `games` (data terbatas). Tidak pernah raise untuk kegagalan LLM."""
    prompt = build_prompt_qa(question, games, profil)
    key = hashlib.sha256(f"{PROMPT_VERSION}|qa|{version}|{prompt}".encode("utf-8")).hexdigest()
    if cache is not None:
        hit = cache.get(key)
        if hit:
            return {**hit, "sumber": "cache"}
    allowed = {int(g["appid"]) for g in games}
    if client is not None and client.available and games:
        for _ in range(2):
            try:
                text, model = client.generate(ATURAN_QA, prompt, max_tokens=1000)
            except Exception:                                        # noqa: BLE001
                break
            ok = parse_and_validate_qa(text, allowed)
            if ok:
                res = {**ok, "model": model}
                if cache is not None:
                    cache.put(key, res)
                return {**res, "sumber": "gemini"}
    return {**fallback_qa(games), "sumber": "fallback", "model": None}
