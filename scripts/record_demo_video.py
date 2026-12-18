"""
Perekam Video Demo Otomatis (.mp4) dengan Narasi AI Bahasa Indonesia (edge-tts + Playwright + ffmpeg).

Alur yang direkam langsung dari aplikasi Streamlit asli (`app.py` + `pages/`):
  0. Kartu Intro (judul sistem & anggota tim)
  1. Beranda: User ID 151603712 -> Hybrid ML -> DL Re-Ranking -> Ringkasan & Kartu GenAI
  2. Beranda: Tanya Jawab AI interaktif berbasis RAG (spek PC RAM 4-8 GB)
  3. Beranda: Mode Mulai Baru (Cold Start) -> tetap melalui ML -> DL -> GenAI
  4. Halaman Breakdown: Recommender (evaluasi 10 metode) & Sentimen DL (Bonus 1 & 2)
  5. Halaman Breakdown: GenAI & RAG (guardrail JSON v3) & Cold Start (tangga fallback)
  6. Kartu Penutup (ringkasan capaian & terima kasih)

Output:
  docs/Demo_Steam_AI_Advisor.mp4 (1280x720 HD, H.264 + AAC audio narator id-ID-ArdiNeural)

Cara menjalankan:
  python scripts/record_demo_video.py
"""
from __future__ import annotations

import asyncio
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = ROOT / "docs" / "Demo_Steam_AI_Advisor.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "id-ID-GadisNeural"
RATE = "+6%"
WIDTH, HEIGHT = 1280, 720
TTS_CACHE_DIR = ROOT / "artifacts" / "_demo_tts_cache"

TEAM_NAME = "[Nama Kelompok]"
TEAM_MEMBERS = [
    "Muhammad Abdillah Naufal Hanif",
    "Muhammad Lutfi Amin Ghifarullah",
    "Sanjaya Wisnu",
    "Muhammad Ridwan Fauzi",
]

NARRATIONS = {
    "00_intro": (
        "Halo! Berikut adalah demo sistem end to end Steam Sentiment Aware Game Advisor dan Refund Risk Guard. "
        "Satu sistem A I terpadu yang menghubungkan Machine Learning, Deep Learning, dan Generative A I secara berantai."
    ),
    "01_beranda_user": (
        "Kita mulai di halaman Beranda. Pertama, kita uji pengguna berriwayat dengan User I D 151603712, pemain Skyrim dan Fallout 4. "
        "Sistem otomatis memilih jalur Hybrid empat komponen untuk menyaring tiga puluh kandidat awal, "
        "lalu model Deep Learning mengurutkan ulang kandidat berdasarkan sentimen ulasan terbaru dan penalti Refund Risk. "
        "Terlihat game aman seperti Half Life 2 dan Dishonored naik empat peringkat, "
        "sementara game berisiko tinggi seperti Borderlands 2 otomatis terlempar keluar dari sepuluh besar. "
        "Di bagian atas, Gemini tiga koma lima Flash Lite merangkum pola rekomendasi, tema utama, dan tiga sorotan penting berdasarkan fakta R A G."
    ),
    "02_tanya_jawab": (
        "Sekarang kita coba fitur Tanya Jawab A I di bagian bawah Beranda. "
        "Kita tanyakan game mana yang paling ringan untuk laptop RAM empat sampai delapan gigabyte. "
        "Gemini menjawab secara jujur hanya berdasarkan spesifikasi minimum P C dan kutipan ulasan asli dari indeks R A G, tanpa mengarang data."
    ),
    "03_cold_start": (
        "Bagaimana jika pengguna baru masuk tanpa riwayat bermain sama sekali? "
        "Kita ubah mode di sidebar menjadi Mulai Baru atau Cold Start, lalu pilih tag Co op dan Survival serta game favorit Portal 2. "
        "Sistem langsung menjalankan jalur Cold Start, tetap menyaringnya lewat skor sentimen Deep Learning, dan tetap menyajikan ringkasan serta kartu rekomendasi yang lengkap."
    ),
    "04_ml_dl": (
        "Aplikasi juga menyediakan empat halaman audit untuk transparansi penuh. "
        "Pada halaman Recommender, terlihat hasil evaluasi sepuluh metode Machine Learning di mana Hybrid empat komponen unggul signifikan dengan N D C G 0 koma 2 8 5 dan coverage 33 koma 6 persen. "
        "Pada halaman Sentimen D L, kita dapat memeriksa lima belas game paling berisiko, perbandingan lima model pada sebelas ribu tujuh ratus sembilan puluh satu ulasan hasil scraping nyata, "
        "serta bukti model Deep Residual N N kita melampaui benchmark publik dengan akurasi 88 koma 8 8 persen dan Macro F 1 0 koma 8 1 1 5."
    ),
    "05_genai_cold": (
        "Selanjutnya, halaman Gen A I dan R A G menampilkan struktur prompt tanpa User I D demi privasi, mesin pencari R A G tiga ribu lima ratus game, kontrak pengaman JSON versi tiga, dan arsip uji live Gemini. "
        "Terakhir, halaman Cold Start menjelaskan empat tangga fallback otomatis beserta grafik evaluasinya."
    ),
    "06_outro": (
        "Demikian demo sistem Steam Sentiment Aware Game Advisor dan Refund Risk Guard dari tim kami. "
        "Personalisasi Machine Learning, proteksi risiko refund Deep Learning, dan penjelasan transparan Generative A I dalam satu aplikasi utuh. Terima kasih!"
    ),
}


# ==============================================================================
# 1. UTILITAS AUDIO (EDGE-TTS -> FALLBACK MACOS DAMAYANTI) & FFMPEG
# ==============================================================================
async def _gen_one_edge_tts(text: str, out_mp3: Path, voice: str) -> None:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=RATE)
    await comm.save(str(out_mp3))


def _gen_one_macos_say(text: str, out_mp3: Path) -> None:
    tmp_aiff = out_mp3.with_suffix(".aiff")
    subprocess.run(
        ["say", "-v", "Damayanti", "-r", "188", "-o", str(tmp_aiff), text],
        check=True,
    )
    if not tmp_aiff.exists() or tmp_aiff.stat().st_size < 16000:
        raise RuntimeError(f"macOS say gagal menghasilkan audio yang valid ({tmp_aiff})")
    subprocess.run(
        [FFMPEG, "-y", "-i", str(tmp_aiff), "-c:a", "libmp3lame", "-b:a", "160k", str(out_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tmp_aiff.unlink(missing_ok=True)


def generate_all_audio(work_dir: Path) -> dict[str, tuple[Path, float]]:
    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_ok = all((TTS_CACHE_DIR / f"{k}.mp3").exists() and (TTS_CACHE_DIR / f"{k}.mp3").stat().st_size > 10000 for k in NARRATIONS)
    if cached_ok:
        print(f"  [TTS] Memakai cache audio dari {TTS_CACHE_DIR.name}")
        return {k: (TTS_CACHE_DIR / f"{k}.mp3", probe_duration(TTS_CACHE_DIR / f"{k}.mp3")) for k in NARRATIONS}

    backend = "edge-tts"

    async def _try_edge(voice: str) -> dict[str, Path]:
        out = {}
        for key, text in NARRATIONS.items():
            mp3 = TTS_CACHE_DIR / f"{key}.mp3"
            await _gen_one_edge_tts(text, mp3, voice)
            out[key] = mp3
        return out

    mp3_map: dict[str, Path] = {}
    for v in (VOICE, "id-ID-ArdiNeural"):
        try:
            mp3_map = asyncio.run(_try_edge(v))
            backend = f"edge-tts ({v})"
            break
        except Exception as err:
            print(f"  [Info] edge-tts ({v}) tidak tersedia ({type(err).__name__}), mencoba cadangan...")

    if not mp3_map:
        backend = "macOS Damayanti (id_ID)"
        for key, text in NARRATIONS.items():
            mp3 = TTS_CACHE_DIR / f"{key}.mp3"
            _gen_one_macos_say(text, mp3)
            mp3_map[key] = mp3

    print(f"  [TTS] Backend aktif: {backend}")
    durations: dict[str, tuple[Path, float]] = {}
    for key, mp3 in mp3_map.items():
        dur = probe_duration(mp3)
        durations[key] = (mp3, dur)
        print(f"  [TTS] {key}: {dur:.2f} dtk")
    return durations


def probe_duration(media_path: Path) -> float:
    proc = subprocess.run(
        [FFMPEG, "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if not m:
        return 5.0
    h, mn, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mn * 60 + sec


# ==============================================================================
# 2. RENDER KARTU INTRO & OUTRO (1280x720 PNG)
# ==============================================================================
def _load_font(size: int, bold: bool = False):
    candidates = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_title_card(out_png: Path, is_outro: bool = False) -> Path:
    img = Image.new("RGB", (WIDTH, HEIGHT), (23, 26, 33))
    draw = ImageDraw.Draw(img)

    # Top bar & right panel
    draw.rectangle([0, 0, WIDTH, 10], fill=(102, 192, 244) if not is_outro else (164, 208, 7))
    draw.rectangle([830, 10, WIDTH, HEIGHT], fill=(27, 40, 56))

    f_tag = _load_font(16, bold=True)
    f_h1 = _load_font(44, bold=True)
    f_sub = _load_font(21, bold=False)
    f_card_h = _load_font(20, bold=True)
    f_card_b = _load_font(16, bold=False)
    f_team = _load_font(28, bold=True)
    f_mem = _load_font(18, bold=True)

    # Badge
    draw.rounded_rectangle([68, 72, 620, 114], radius=18, fill=(35, 53, 74), outline=(102, 192, 244), width=2)
    badge_txt = "PT NEURONWORKS INDONESIA · ILT 5 · DEMO SISTEM AI" if not is_outro else "TERIMA KASIH · TUGAS BESAR PELATIHAN AI"
    draw.text((90, 84), badge_txt, fill=(102, 192, 244), font=f_tag)

    # Main Title
    if not is_outro:
        draw.text((68, 150), "Steam Sentiment-Aware\nGame Advisor &\nRefund-Risk Guard", fill=(255, 255, 255), font=f_h1, spacing=10)
        draw.text((68, 355), "Demo End-to-End: Hybrid ML → Deep Learning\nSentiment Re-Ranking → Gemini 3.5 + RAG", fill=(203, 213, 225), font=f_sub, spacing=8)
    else:
        draw.text((68, 165), "Satu Sistem AI Utuh:\nML → DL → GenAI", fill=(255, 255, 255), font=f_h1, spacing=12)
        draw.text((68, 310), "Personalisasi Hybrid  ·  Proteksi Risiko Refund\nPenjelasan Transparan & Anti-Halusinasi", fill=(164, 208, 7), font=f_sub, spacing=10)

    # 3 Pillar Cards
    pillars = [
        ("ML", "Hybrid 4-Komp.\nNDCG@10 0,285", (102, 192, 244)),
        ("DL", "Deep ResNN\nAcc 88,88%", (164, 208, 7)),
        ("GenAI", "Gemini + RAG\nJSON v3 Guard", (192, 132, 252)),
    ]
    for i, (t, b, col) in enumerate(pillars):
        x = 68 + i * 242
        draw.rounded_rectangle([x, 475, x + 224, 600], radius=12, fill=(35, 53, 74), outline=col, width=2)
        draw.text((x + 18, 492), t, fill=col, font=f_card_h)
        draw.text((x + 18, 526), b, fill=(255, 255, 255), font=f_card_b, spacing=5)

    # Right team panel
    draw.text((870, 125), "TIM PENGEMBANG", fill=(102, 192, 244), font=f_tag)
    draw.text((870, 158), TEAM_NAME, fill=(255, 255, 255), font=f_team)
    draw.rectangle([870, 204, 1220, 207], fill=(102, 192, 244))

    for idx, mem in enumerate(TEAM_MEMBERS):
        y = 240 + idx * 74
        draw.rounded_rectangle([870, y, 1230, y + 58], radius=10, fill=(23, 26, 33))
        draw.rectangle([870, y, 878, y + 58], fill=(164, 208, 7) if idx % 2 == 0 else (102, 192, 244))
        draw.text((894, y + 18), mem, fill=(255, 255, 255), font=f_mem)

    draw.text((870, 610), "Desember 2026 · Streamlit + Python", fill=(148, 163, 184), font=f_card_b)
    img.save(out_png)
    return out_png


def make_still_clip(png_path: Path, mp3_path: Path, duration: float, out_mp4: Path) -> None:
    cmd = [
        FFMPEG, "-y",
        "-loop", "1", "-i", str(png_path),
        "-i", str(mp3_path),
        "-c:v", "libx264", "-t", f"{duration + 0.6:.2f}",
        "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def mux_video_and_audio(raw_webm: Path, mp3_path: Path, target_dur: float, out_mp4: Path, trim_start: float = 0.0) -> None:
    raw_dur = max(1.0, probe_duration(raw_webm) - trim_start)
    final_dur = target_dur + 0.5
    # Sesuaikan kecepatan secara halus agar seluruh adegan (sampai akhir jawaban!) pas dengan durasi narasi
    if raw_dur > final_dur:
        pts_factor = final_dur / raw_dur
        vf = (
            f"setpts={pts_factor:.4f}*PTS,"
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=#171a21,fps=30"
        )
    else:
        pad_sec = max(0.5, final_dur - raw_dur + 0.3)
        vf = (
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=#171a21,"
            f"tpad=stop_mode=clone:stop_duration={pad_sec:.2f},fps=30"
        )
    cmd = [FFMPEG, "-y"]
    if trim_start > 0:
        cmd += ["-ss", f"{trim_start:.2f}"]
    cmd += [
        "-i", str(raw_webm),
        "-i", str(mp3_path),
        "-vf", vf,
        "-t", f"{final_dur:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
        "-map", "0:v:0", "-map", "1:a:0",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ==============================================================================
# 3. STREAMLIT SERVER + PLAYWRIGHT SCENE RECORDER
# ==============================================================================
def find_free_port(start: int = 8511) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def start_streamlit(port: int) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/_stcore/health"
    for _ in range(90):
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("Server Streamlit gagal siap dalam 45 detik.")


def smooth_scroll(page, target_y: int, steps: int = 20, step_wait: float = 0.06) -> None:
    cur = page.evaluate("""() => {
        const cands = [
            document.querySelector('section.stMain'),
            document.querySelector('section.main'),
            document.querySelector('[data-testid="stMain"]'),
            document.querySelector('[data-testid="stAppViewContainer"]'),
            document.scrollingElement,
        ].filter(Boolean);
        for (const el of cands) {
            if (el.scrollHeight > el.clientHeight + 20) return el.scrollTop;
        }
        return window.scrollY || 0;
    }""")
    for i in range(1, steps + 1):
        y = int(cur + (target_y - cur) * (i / steps))
        page.evaluate("""(y) => {
            const cands = [
                document.querySelector('section.stMain'),
                document.querySelector('section.main'),
                document.querySelector('[data-testid="stMain"]'),
                document.querySelector('[data-testid="stAppViewContainer"]'),
                document.scrollingElement,
            ].filter(Boolean);
            for (const el of cands) {
                if (el.scrollHeight > el.clientHeight + 20) el.scrollTop = y;
            }
            window.scrollTo(0, y);
        }""", y)
        time.sleep(step_wait)


def scroll_to_selector(page, selector: str, index: int = 0) -> None:
    page.evaluate(
        """([sel, idx]) => {
            const els = document.querySelectorAll(sel);
            if (els[idx]) {
                els[idx].scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
        }""",
        [selector, index],
    )


def wait_streamlit_idle(page, extra: float = 0.8, timeout_ms: int = 45000) -> None:
    try:
        page.locator('[data-testid="stSpinner"]').wait_for(state="detached", timeout=timeout_ms)
    except Exception:
        pass
    try:
        page.locator('[data-testid="stStatusWidget"]').wait_for(state="detached", timeout=timeout_ms)
    except Exception:
        pass
    time.sleep(extra)


def record_scene(browser, work_dir: Path, name: str, fn) -> Path:
    rec_dir = work_dir / f"rec_{name}"
    rec_dir.mkdir(parents=True, exist_ok=True)
    ctx = browser.new_context(
        viewport={"width": WIDTH, "height": HEIGHT},
        record_video_dir=str(rec_dir),
        record_video_size={"width": WIDTH, "height": HEIGHT},
    )
    page = ctx.new_page()
    fn(page)
    video_path = Path(page.video.path())
    ctx.close()
    print(f"  [REC] {name} -> {video_path.name} ({probe_duration(video_path):.2f} dtk)")
    return video_path


def build_demo_video() -> Path:
    work_dir = Path(tempfile.mkdtemp(prefix="steam_demo_vid_"))
    print("1/4 Menghasilkan narasi AI Bahasa Indonesia (edge-tts id-ID-ArdiNeural)...")
    audio_info = generate_all_audio(work_dir)

    print("2/4 Menjalankan server Streamlit lokal...")
    port = find_free_port(8511)
    base_url = f"http://127.0.0.1:{port}"
    server = start_streamlit(port)
    print(f"  Streamlit aktif di {base_url}")

    clips: list[Path] = []
    try:
        # Intro clip
        intro_png = render_title_card(work_dir / "intro.png", is_outro=False)
        c0 = work_dir / "clip_00_intro.mp4"
        make_still_clip(intro_png, audio_info["00_intro"][0], audio_info["00_intro"][1], c0)
        clips.append(c0)

        print("3/4 Merekam 5 adegan langsung dari aplikasi Streamlit (Playwright + Chrome)...")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)

            # Warm-up halaman pertama (tidak direkam) agar cache Streamlit siap
            warm_ctx = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT})
            warm_page = warm_ctx.new_page()
            warm_page.goto(base_url, wait_until="networkidle")
            wait_streamlit_idle(warm_page, extra=1.5)
            warm_ctx.close()

            # SCENE 1: Beranda — User 151603712 (Hybrid ML -> DL -> Live Gemini)
            def scene_01(page):
                page.goto(base_url, wait_until="networkidle")
                wait_streamlit_idle(page, extra=1.5)
                uid_box = page.get_by_placeholder("mis. 151603712")
                uid_box.click()
                uid_box.fill("151603712")
                uid_box.press("Enter")
                time.sleep(0.8)
                page.get_by_role("button", name="Tampilkan rekomendasi").click()
                wait_streamlit_idle(page, extra=2.0, timeout_ms=60000)
                page.locator(".sumbox").wait_for(state="visible", timeout=30000)
                # Scroll ke Ringkasan GenAI + 3 Sorotan
                scroll_to_selector(page, ".sumbox", 0)
                time.sleep(10.0)
                # Lanjut ke Kartu #1 (CS:GO) & #2 (Portal 2)
                scroll_to_selector(page, ".gname", 0)
                time.sleep(7.5)
                scroll_to_selector(page, ".gname", 2)
                time.sleep(7.0)
                # Lanjut ke Kartu #6 (Half-Life 2 naik +4!)
                scroll_to_selector(page, ".gname", 5)
                time.sleep(7.5)
                # Lanjut ke Kartu #8 (Dishonored naik +4!)
                scroll_to_selector(page, ".gname", 7)
                time.sleep(6.5)

            w1 = record_scene(browser, work_dir, "01_beranda_user", scene_01)
            c1 = work_dir / "clip_01.mp4"
            mux_video_and_audio(w1, audio_info["01_beranda_user"][0], audio_info["01_beranda_user"][1], c1)
            clips.append(c1)

            # SCENE 2: Beranda — Tanya Jawab AI (RAG Live)
            def scene_02(page):
                page.goto(base_url, wait_until="networkidle")
                wait_streamlit_idle(page, extra=0.8)
                uid_box = page.get_by_placeholder("mis. 151603712")
                uid_box.fill("151603712")
                uid_box.press("Enter")
                time.sleep(0.4)
                page.get_by_role("button", name="Tampilkan rekomendasi").click()
                wait_streamlit_idle(page, extra=1.0, timeout_ms=60000)
                # Scroll ke bagian Tanya Jawab & klik tombol contoh pertanyaan
                q_btn = page.get_by_role("button", name="Mana yang paling ringan untuk laptop RAM 4-8GB tanpa kartu grafis mahal?")
                q_btn.scroll_into_view_if_needed()
                time.sleep(1.8)
                q_btn.click()
                # Tunggu hingga jawaban asisten (stChatMessage kedua) benar-benar muncul!
                page.locator('[data-testid="stChatMessage"]').nth(1).wait_for(state="visible", timeout=60000)
                wait_streamlit_idle(page, extra=1.0, timeout_ms=30000)
                page.locator('[data-testid="stChatMessage"]').nth(1).scroll_into_view_if_needed()
                time.sleep(9.0)

            w2 = record_scene(browser, work_dir, "02_tanya_jawab", scene_02)
            c2 = work_dir / "clip_02.mp4"
            mux_video_and_audio(w2, audio_info["02_tanya_jawab"][0], audio_info["02_tanya_jawab"][1], c2, trim_start=3.5)
            clips.append(c2)

            # SCENE 3: Beranda — Mulai Baru (Cold Start)
            def scene_03(page):
                page.goto(base_url, wait_until="networkidle")
                wait_streamlit_idle(page, extra=1.2)
                page.get_by_text("Mulai baru (cold start)").click()
                wait_streamlit_idle(page, extra=1.0)
                # Pilih 2 tag + 1 game favorit (tutup dropdown dengan Escape agar tombol tidak ketutup)
                ms = page.locator('[data-testid="stMultiSelect"] input')
                ms.nth(0).click()
                ms.nth(0).fill("Co-op")
                time.sleep(0.5)
                ms.nth(0).press("Enter")
                time.sleep(0.4)
                ms.nth(0).fill("Survival")
                time.sleep(0.5)
                ms.nth(0).press("Enter")
                time.sleep(0.4)
                page.keyboard.press("Escape")
                time.sleep(0.5)

                ms.nth(1).click()
                ms.nth(1).fill("Portal 2")
                time.sleep(0.6)
                ms.nth(1).press("Enter")
                time.sleep(0.4)
                page.keyboard.press("Escape")
                time.sleep(0.6)

                btn = page.get_by_role("button", name="Tampilkan rekomendasi")
                btn.scroll_into_view_if_needed()
                btn.click(force=True)
                wait_streamlit_idle(page, extra=2.5, timeout_ms=60000)
                page.locator(".sumbox").wait_for(state="visible", timeout=30000)
                scroll_to_selector(page, ".sumbox", 0)
                time.sleep(6.5)
                scroll_to_selector(page, ".gname", 1)
                time.sleep(6.5)

            w3 = record_scene(browser, work_dir, "03_cold_start", scene_03)
            c3 = work_dir / "clip_03.mp4"
            mux_video_and_audio(w3, audio_info["03_cold_start"][0], audio_info["03_cold_start"][1], c3)
            clips.append(c3)

            # SCENE 4: Halaman Breakdown Recommender & Sentimen DL
            def scene_04(page):
                page.goto(f"{base_url}/Recommender", wait_until="networkidle")
                wait_streamlit_idle(page, extra=1.8)
                smooth_scroll(page, 650, steps=22, step_wait=0.07)
                time.sleep(3.5)
                smooth_scroll(page, 1380, steps=24, step_wait=0.07)
                time.sleep(4.0)
                page.goto(f"{base_url}/Sentimen_DL", wait_until="networkidle")
                wait_streamlit_idle(page, extra=2.0)
                smooth_scroll(page, 620, steps=22, step_wait=0.07)
                time.sleep(3.5)
                smooth_scroll(page, 1350, steps=24, step_wait=0.07)
                time.sleep(5.0)
                smooth_scroll(page, 1950, steps=22, step_wait=0.07)
                time.sleep(4.0)

            w4 = record_scene(browser, work_dir, "04_ml_dl", scene_04)
            c4 = work_dir / "clip_04.mp4"
            mux_video_and_audio(w4, audio_info["04_ml_dl"][0], audio_info["04_ml_dl"][1], c4)
            clips.append(c4)

            # SCENE 5: Halaman Breakdown GenAI & RAG + Cold Start
            def scene_05(page):
                page.goto(f"{base_url}/GenAI_RAG", wait_until="networkidle")
                wait_streamlit_idle(page, extra=1.8)
                smooth_scroll(page, 560, steps=20, step_wait=0.07)
                time.sleep(3.0)
                smooth_scroll(page, 1300, steps=22, step_wait=0.07)
                time.sleep(3.5)
                page.goto(f"{base_url}/Cold_Start", wait_until="networkidle")
                wait_streamlit_idle(page, extra=1.8)
                smooth_scroll(page, 650, steps=22, step_wait=0.07)
                time.sleep(4.0)

            w5 = record_scene(browser, work_dir, "05_genai_cold", scene_05)
            c5 = work_dir / "clip_05.mp4"
            mux_video_and_audio(w5, audio_info["05_genai_cold"][0], audio_info["05_genai_cold"][1], c5)
            clips.append(c5)

            browser.close()

        # Outro clip
        outro_png = render_title_card(work_dir / "outro.png", is_outro=True)
        c6 = work_dir / "clip_06_outro.mp4"
        make_still_clip(outro_png, audio_info["06_outro"][0], audio_info["06_outro"][1], c6)
        clips.append(c6)

        print("4/4 Menggabungkan semua adegan menjadi 1 video HD (.mp4)...")
        concat_txt = work_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips), encoding="utf-8")
        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                FFMPEG, "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                str(OUT_MP4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        total_dur = probe_duration(OUT_MP4)
        print(f"BERHASIL: {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB, durasi {total_dur:.1f} dtk)")
        return OUT_MP4
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    build_demo_video()
