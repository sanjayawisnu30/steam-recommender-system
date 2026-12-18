"""Uji aplikasi Streamlit secara headless (streamlit.testing.AppTest): tiap halaman tampil tanpa galat,
dan alur utama Beranda bekerja untuk tiga jenis user. Tidak ada panggilan jaringan (Gemini dimatikan).

    python tests/test_app.py
"""
import os
import sys
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = []


def check(nama, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'GAGAL'} {nama}" + (f"  [{detail}]" if detail and not cond else ""))


def radio(at, label):
    return next(r for r in at.radio if r.label == label)


def errors(at):
    return [str(e.value) for e in at.exception]


def main():
    os.environ["STEAM_AI_CACHE_DIR"] = tempfile.mkdtemp()  # hermetik: jangan baca cache jawaban Gemini asli
    # 1. Beranda: tampil awal
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    check("Beranda tampil tanpa galat", not at.exception, str(errors(at)))
    check("Beranda punya tombol Tampilkan rekomendasi", any("Tampilkan" in b.label for b in at.button))

    # Matikan GenAI di uji: uji TIDAK boleh memakai kuota API / jaringan (jika .env berisi kunci asli)
    at.toggle[0].set_value(False).run()
    check("tombol GenAI bisa dimatikan", at.toggle[0].value is False)

    # 2. user dengan riwayat banyak (contoh pertama kelompok pertama)
    at.button[0].click().run()
    h = at.session_state["hasil"]
    check("user berriwayat: hasil 10 kartu, jalur hybrid", not at.exception and len(h["kartu"]) == 10 and h["jalur"] == "hybrid", str(errors(at)))
    check("ringkasan memakai templat (GenAI dimatikan di uji, tanpa jaringan)", h["sumber_ringkasan"] == "fallback")

    # 2b. Tanya Jawab di Beranda, cakupan rekomendasi lalu katalog (GenAI dimatikan -> tanpa jaringan)
    check("ringkasan fallback memuat tema & sorotan paling_cocok", bool(h["tema"]) and "paling_cocok" in h["sorotan"])
    at.chat_input[0].set_value("Game mana yang berisiko dan apa keluhan pemainnya?").run()
    chat = at.session_state["chat"]
    check("Tanya Jawab rekomendasi: 1 jawaban fallback, konteks = 10 kartu, tanpa galat",
          not at.exception and len(chat) == 1 and chat[0]["r"]["cakupan"] == "rekomendasi" and len(chat[0]["r"]["game_konteks"]) == 10, str(errors(at)))
    radio(at, "Cakupan data").set_value("Seluruh katalog").run()
    at.chat_input[0].set_value("Game horor yang bisa dimainkan sendiri").run()
    chat = at.session_state["chat"]
    check("Tanya Jawab katalog: jawaban dari data (5 game konteks), tanpa galat",
          not at.exception and len(chat) == 2 and chat[1]["r"]["cakupan"] == "katalog" and len(chat[1]["r"]["game_konteks"]) == 5, str(errors(at)))
    radio(at, "Cakupan data").set_value("Rekomendasi ini").run()

    # 3. user 1-2 game
    at.selectbox[0].select("Riwayat sangat sedikit (1–2 game)").run()
    at.button[0].click().run()
    check("user 1-2 game: jalur light", not at.exception and at.session_state["hasil"]["jalur"] == "light", str(errors(at)))
    check("rekomendasi baru mengosongkan percakapan lama", at.session_state["chat"] == [])

    # 4. ketik ID tak dikenal -> pesan galat jelas, bukan crash
    at.text_input[0].set_value("1").run()
    check("User ID tak dikenal -> pesan error ramah", not at.exception and len(at.error) == 1, str(errors(at)))
    at.text_input[0].set_value("").run()

    # 5. cold start dari tag + game favorit
    radio(at, "Siapa penggunanya?").set_value("Mulai baru (cold start)").run()
    at.multiselect[0].set_value(["Co-op", "Survival"]).run()
    at.multiselect[1].set_value(["Portal 2"]).run()
    at.button[0].click().run()
    h = at.session_state["hasil"]
    check("cold start tag+favorit: 10 kartu & tanpa galat", not at.exception and len(h["kartu"]) == 10 and h["jalur"] == "cold_preferensi", str(errors(at)))
    check("game favorit tidak direkomendasikan lagi", all("Portal 2" != k["name"] for k in h["kartu"]))

    # 6. cold start kosong -> populer
    at.multiselect[0].set_value([]).run()
    at.multiselect[1].set_value([]).run()
    at.button[0].click().run()
    check("cold start kosong: populer", not at.exception and at.session_state["hasil"]["jalur"] == "cold_populer", str(errors(at)))

    # 7. halaman breakdown
    for f in sorted((ROOT / "pages").glob("*.py")):
        pg = AppTest.from_file(str(f), default_timeout=120).run()
        check(f"halaman {f.name} tampil tanpa galat", not pg.exception, str(errors(pg)))

    ok = all(RESULTS)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} lolos" + ("  -> SEMUA OK" if ok else "  -> ADA YANG GAGAL"))
    return ok


def test_semua():
    assert main()


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
