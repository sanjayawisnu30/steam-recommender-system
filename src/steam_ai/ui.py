"""Pembantu tampilan Streamlit: pemuatan pipeline, gaya, kartu game, dan grafik.

Warna grafik: palet kategorikal tervalidasi (biru, oranye, aqua, kuning) + sorotan oranye untuk "model kita".
Warna status risiko selalu disertai ikon dan teks (tidak pernah warna saja).
"""
from __future__ import annotations

import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from .paths import ART_DIR

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# status -> (ikon, label, latar, teks)
RISK = {
    "Low Risk": ("✓", "Aman", "#e6f6ea", "#006c10"),
    "Medium Risk": ("▲", "Waspada", "#fff3d6", "#7a5600"),
    "High Risk": ("✖", "Berisiko", "#fde4e4", "#a12a2b"),
    "Historical Only": ("ⓘ", "Hanya data historis", "#eeeeee", "#555555"),
    "Insufficient Data": ("ⓘ", "Ulasan kurang", "#eeeeee", "#555555"),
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
    .badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12.5px;font-weight:600;margin:0 6px 4px 0;border:1px solid rgba(0,0,0,.08)}
    .muted{color:#666}
    .rank{font-size:26px;font-weight:700;color:#257de0;line-height:1.1}
    .gname{font-size:18px;font-weight:650}
    .risknote{background:#fff3d6;border-left:4px solid #f2a600;padding:6px 12px;border-radius:6px;font-size:14px;margin:6px 0}
    .sumbox{background:#f3f7fd;border:1px solid #cfe3f8;border-radius:12px;padding:14px 18px}
    </style>""", unsafe_allow_html=True)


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
        pos = f'<span class="badge" style="background:#e6f6ea;color:#006c10">▲ naik {geser} dari urutan ML</span>'
    elif geser < 0:
        pos = f'<span class="badge" style="background:#fde4e4;color:#a12a2b">▼ turun {-geser} dari urutan ML</span>'
    else:
        pos = '<span class="badge" style="background:#eeeeee;color:#555">= sama dengan urutan ML</span>'
    senti = (f'<span class="badge" style="background:#eef4fc;color:#0f4a96">Sentimen {k["dl_sentiment_score"] * 100:.0f}%'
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
    return (ch.configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelLimit=320)
              .configure_view(strokeWidth=0).configure_legend(labelColor=INK2, titleColor=INK2, orient="top"))


def bar_h(df: pd.DataFrame, label: str, value: str, err: str | None = None, highlight=(), title: str = "",
          fmt: str = ".3f", height: int | None = None, x_title: str = "") -> alt.Chart:
    """Batang horizontal berurut menurun; sorotan oranye, lainnya biru; label nilai di ujung batang."""
    d = df.copy()
    d["_hl"] = d[label].isin(highlight)
    d["_hi"] = d[value] + (d[err] if err else 0)
    y = alt.Y(f"{label}:N", sort="-x", title=None)
    col = alt.Color("_hl:N", scale=alt.Scale(domain=[True, False], range=[ORANGE, BLUE]), legend=None)
    base = alt.Chart(d).encode(y=y)
    bars = base.mark_bar(cornerRadiusEnd=4, size=14).encode(x=alt.X(f"{value}:Q", title=x_title), color=col)
    layers = [bars]
    if err:
        d["_lo"], d["_up"] = d[value] - d[err], d[value] + d[err]
        layers.append(alt.Chart(d).mark_rule(color=INK2, strokeWidth=1.2).encode(y=y, x="_lo:Q", x2="_up:Q"))
    xt = "_hi" if err else value
    layers.append(base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        x=alt.X(f"{xt}:Q"), text=alt.Text(f"{value}:Q", format=fmt)))
    ch = alt.layer(*layers, data=d).properties(title=title, height=height or max(120, 26 * len(d)))
    return _style(ch)


def line_multi(df: pd.DataFrame, x: str, y: str, series: str, order: list[str], title: str = "",
               x_title: str = "", y_title: str = "") -> alt.Chart:
    """Garis multi-seri (urutan warna tetap) dengan label langsung di titik terakhir + legenda."""
    scale = alt.Scale(domain=order, range=SERIES[:len(order)])
    base = alt.Chart(df).encode(x=alt.X(f"{x}:O", title=x_title), y=alt.Y(f"{y}:Q", title=y_title),
                                color=alt.Color(f"{series}:N", scale=scale, sort=order, title=None))
    last = df[df[x] == df[x].max()]
    lab = alt.Chart(last).mark_text(align="left", dx=8, fontSize=11.5).encode(
        x=alt.X(f"{x}:O"), y=alt.Y(f"{y}:Q"), text=alt.Text(f"{y}:Q", format=".3f"),
        color=alt.Color(f"{series}:N", scale=scale, legend=None))
    ch = alt.layer(base.mark_line(strokeWidth=2.2), base.mark_circle(size=70, stroke="#ffffff", strokeWidth=2), lab,
                   data=df).properties(title=title, height=300)
    return _style(ch)
