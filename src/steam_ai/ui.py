"""Pembantu tampilan Streamlit: pemuatan pipeline, gaya, kartu game, dan grafik.

Tema: gelap ala Steam (navy #1b2838, biru muda #66c0f4, hijau #a4d007 untuk aksi utama).
Warna grafik: biru Steam, oranye (sorotan "model kita"), aqua, kuning.
Warna status risiko selalu disertai ikon dan teks (tidak pernah warna saja).
"""
from __future__ import annotations

import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from .paths import ART_DIR

BLUE, ORANGE, AQUA, YELLOW = "#66c0f4", "#f47230", "#2ec4a6", "#f2c744"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, INK2, GRID, AXIS = "#e5eef5", "#8f98a0", "#2a3a4d", "#3d5873"

# status -> (ikon, label, latar, teks)
RISK = {
    "Low Risk": ("✓", "Aman", "#25421a", "#a4d007"),
    "Medium Risk": ("▲", "Waspada", "#4a3b12", "#f2c744"),
    "High Risk": ("✖", "Berisiko", "#4d2124", "#ff8a8a"),
    "Historical Only": ("ⓘ", "Hanya data historis", "#2a3a4d", "#9fb0bf"),
    "Insufficient Data": ("ⓘ", "Ulasan kurang", "#2a3a4d", "#9fb0bf"),
}
JALUR = {
    "hybrid": "Hybrid penuh (riwayat cukup)",
    "light": "Light (riwayat 1–2 game)",
    "cold_preferensi": "Cold start · dari tag pilihan",
    "cold_favorit": "Cold start · dari game favorit",
    "cold_populer": "Cold start · populer",
}
SUMBER = {"gemini": "Ditulis oleh Gemini", "cache": "Dari cache (ditulis Gemini sebelumnya)",
          "fallback": "Templat statis (ringkasan AI tidak tersedia)"}

BOOT_ERR = ("Artefak belum lengkap. Ikuti urutan di README (bagian *Urutan menjalankan*): jalankan notebook DL, "
            "notebook GenAI, lalu `python scripts/02_build_recommender.py`.")


def inject_css() -> None:
    st.markdown("""<style>
    .block-container{padding-top:2.5rem;max-width:1200px}
    h1{font-weight:300;letter-spacing:.2px;color:#fff;border-bottom:2px solid #2a475e;padding-bottom:.4rem}
    h2,h3{font-weight:400;color:#fff}
    [data-testid="stSidebar"]{border-right:1px solid #000}
    div[data-testid="stVerticalBlockBorderWrapper"]{background:#16202d;border-color:#2a475e}
    div.stButton>button[kind="primary"]{background:linear-gradient(90deg,#75b022,#588a1b);border:0;color:#fff;font-weight:600}
    div.stButton>button[kind="primary"]:hover{background:linear-gradient(90deg,#8ed629,#6aa621);color:#fff}
    div.stButton>button:not([kind="primary"]){background:#2a475e;border:0;color:#c7d5e0}
    div.stButton>button:not([kind="primary"]):hover{background:#3d6c8d;color:#fff}
    [data-testid="stMetricValue"]{font-size:1.7rem;white-space:normal;overflow:visible;text-overflow:clip;line-height:1.15}
    [data-testid="stMetricValue"]>div{white-space:normal;overflow:visible;text-overflow:clip}
    .sekat{margin:2.2rem 0 1rem;padding:8px 14px;background:#16202d;border-left:3px solid #66c0f4;color:#66c0f4;font-size:13px;letter-spacing:1.5px;text-transform:uppercase}
    .badge{display:inline-block;padding:2px 10px;border-radius:3px;font-size:12.5px;font-weight:600;margin:0 6px 4px 0}
    .muted{color:#8f98a0}
    .rank{font-size:26px;font-weight:700;color:#66c0f4;line-height:1.1}
    .gname{font-size:18px;font-weight:600;color:#fff}
    .risknote{background:#3a3014;border-left:3px solid #f2c744;padding:6px 12px;border-radius:2px;font-size:14px;margin:6px 0}
    .sumbox{background:#16202d;border-left:3px solid #66c0f4;padding:14px 18px;border-radius:2px}
    </style>""", unsafe_allow_html=True)


def sekat(judul: str) -> None:
    """Pembatas antar bagian halaman (bagian uji coba di atas, penjelasan cara kerja di bawah)."""
    st.markdown(f'<div class="sekat">{html.escape(judul)}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model dan indeks…")
def _pipeline():
    from .pipeline import Pipeline
    return Pipeline.load()


def load_pipeline():
    """Muat Pipeline (di-cache). Bila artefak belum ada, tampilkan petunjuk dan hentikan halaman."""
    try:
        return _pipeline()
    except FileNotFoundError as e:
        st.error(f"{BOOT_ERR}\n\nBerkas yang hilang: `{getattr(e, 'filename', e)}`")
        st.stop()


def load_json(name: str):
    p = ART_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def need(data, perintah: str):
    """Hentikan halaman dengan petunjuk bila data laporan belum dibuat."""
    if data is None:
        st.info(f"Data belum tersedia. Jalankan: `{perintah}`")
        st.stop()
    return data


# ---------------------------------------------------------------------------------------- kartu game
def risk_badge(risk: str) -> str:
    ic, lab, bg, fg = RISK.get(risk, RISK["Historical Only"])
    return f'<span class="badge" style="background:{bg};color:{fg}">{ic} {lab}</span>'


def render_card(k: dict) -> None:
    geser = k["rank_before"] - k["rank_after"]
    if geser > 0:
        pos = f'<span class="badge" style="background:#25421a;color:#a4d007">▲ naik {geser} dari urutan ML</span>'
    elif geser < 0:
        pos = f'<span class="badge" style="background:#4d2124;color:#ff8a8a">▼ turun {-geser} dari urutan ML</span>'
    else:
        pos = '<span class="badge" style="background:#2a3a4d;color:#9fb0bf">= sama dengan urutan ML</span>'
    senti = (f'<span class="badge" style="background:#1f3b54;color:#66c0f4">Sentimen {k["dl_sentiment_score"] * 100:.0f}%'
             f'{" · " + str(k["n_recent_reviews"]) + " ulasan" if k["sumber_sentimen"] == "DL" else " (historis)"}</span>')
    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        with c1:
            if k["banner"]:
                st.image(k["banner"], width="stretch")
            else:
                st.caption("Banner tidak tersedia")
        with c2:
            harga = "Gratis" if k["price"] == 0 else f"${k['price']:.2f}"
            st.markdown(f'<span class="rank">#{k["rank_after"]}</span> &nbsp;<span class="gname">{html.escape(k["name"])}</span>'
                        f' &nbsp;<span class="muted">{harga} · {html.escape(str(k["genres"]).replace(";", ", "))}</span>',
                        unsafe_allow_html=True)
            st.markdown(risk_badge(k["refund_risk"]) + senti + pos, unsafe_allow_html=True)
            if k.get("alasan"):
                st.write(k["alasan"])
            if k.get("catatan_risiko"):
                st.markdown(f'<div class="risknote">⚠ {html.escape(k["catatan_risiko"])}</div>', unsafe_allow_html=True)
        with st.expander("Detail data"):
            a, b = st.columns(2)
            a.markdown(f"**Skor ML:** {k['ml_score']:.2f} ({k['dorongan_utama']})  \n**Skor akhir:** {k['final_score']:.2f}  \n"
                       f"**Sumber sentimen:** {k['sumber_sentimen']}")
            b.markdown(f"**Deskripsi:** {k['deskripsi'] or 'tidak tersedia'}")
            st.markdown(f"**Spesifikasi PC:** {k['spek_pc']}")
            q1, q2 = st.columns(2)
            q1.markdown("**Ulasan positif**\n\n" + ("\n\n".join(f"> {q}" for q in k["kutipan_pos"]) or "_tidak tersedia_"))
            q2.markdown("**Ulasan negatif**\n\n" + ("\n\n".join(f"> {q}" for q in k["kutipan_neg"]) or "_tidak tersedia_"))


# ---------------------------------------------------------------------------------------- grafik
def _style(ch: alt.Chart) -> alt.Chart:
    return (ch.configure(background="rgba(0,0,0,0)")
              .configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, gridWidth=0.6, domainColor=AXIS, tickColor=AXIS,
                              labelLimit=320, tickCount=8, titleFontWeight="normal", titlePadding=10)
              .configure_title(color=INK, anchor="start", fontSize=14, fontWeight="normal", offset=12)
              .configure_view(strokeWidth=0)
              .configure_legend(labelColor=INK2, titleColor=INK2, orient="top", symbolType="stroke"))


def bar_h(df: pd.DataFrame, label: str, value: str, err: str | None = None, highlight=(), title: str = "",
          fmt: str = ".3f", height: int | None = None, x_title: str = "") -> alt.Chart:
    """Batang horizontal berurut menurun; sorotan oranye, lainnya biru; label nilai di ujung batang."""
    d = df.copy()
    d["_hl"] = d[label].isin(highlight)
    d["_hi"] = d[value] + (d[err] if err else 0)
    order = d.sort_values(value, ascending=False)[label].tolist()   # urutan eksplisit: sort="-x" tidak konsisten antar layer
    y = alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(grid=False, ticks=False, domain=False, labelPadding=8, labelOverlap=False))
    top = float((d["_hi"]).max())
    col = alt.Color("_hl:N", scale=alt.Scale(domain=[True, False], range=[ORANGE, BLUE]), legend=None)
    base = alt.Chart(d).encode(y=y)
    bars = base.mark_bar(cornerRadiusEnd=4, size=14).encode(x=alt.X(f"{value}:Q", title=x_title, scale=alt.Scale(domain=[0, top * 1.14], nice=False)), color=col)
    layers = [bars]
    if err:
        d["_lo"], d["_up"] = d[value] - d[err], d[value] + d[err]
        layers.append(alt.Chart(d).mark_rule(color=INK, opacity=.55, strokeWidth=1.2).encode(y=y, x="_lo:Q", x2="_up:Q"))
    xt = "_hi" if err else value
    layers.append(base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        x=alt.X(f"{xt}:Q"), text=alt.Text(f"{value}:Q", format=fmt)))
    ch = alt.layer(*layers, data=d).properties(title=title, height=height or alt.Step(30))
    return _style(ch)


def line_multi(df: pd.DataFrame, x: str, y: str, series: str, order: list[str], title: str = "",
               x_title: str = "", y_title: str = "") -> alt.Chart:
    """Garis multi-seri (urutan warna tetap) dengan label langsung di titik terakhir + legenda."""
    scale = alt.Scale(domain=order, range=SERIES[:len(order)])
    base = alt.Chart(df).encode(x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0, grid=False)),
                                y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=True, domain=[0, float(df[y].max()) * 1.12], nice=False)),
                                color=alt.Color(f"{series}:N", scale=scale, sort=order, title=None))
    last = df[df[x] == df[x].max()].sort_values(y).copy()
    gap, pos, prev = float(df[y].max()) * 0.06, [], None   # geser label yang terlalu rapat agar tidak bertumpuk
    for v in last[y]:
        prev = v if prev is None else max(v, prev + gap)
        pos.append(prev)
    last["_ylab"] = pos
    lab = alt.Chart(last).mark_text(align="left", dx=8, fontSize=11.5).encode(
        x=alt.X(f"{x}:O"), y=alt.Y("_ylab:Q"), text=alt.Text(f"{y}:Q", format=".3f"),
        color=alt.Color(f"{series}:N", scale=scale, sort=order, title=None))
    ch = alt.layer(base.mark_line(strokeWidth=2.4), base.mark_circle(size=70, stroke="#1b2838", strokeWidth=2), lab,
                   data=df).properties(title=title, height=340)
    return _style(ch)
