"""
Generator Deck Presentasi PowerPoint (.pptx) — Tugas Besar Pelatihan AI (PT Neuronworks Indonesia ILT 5).

Membaca angka evaluasi & artefak ASLI dari `artifacts/`:
  - recommender_report.json
  - route_eval.json
  - dl_evaluation.json
  - game_sentiment_summary.parquet
  - recommender.joblib (re-ranking nyata User 151603712)

Menghasilkan:
  - docs/Presentasi_Steam_AI_Advisor.pptx (14 slide 16:9 + grafik resolusi tinggi + speaker notes)

Cara menjalankan:
  python scripts/build_presentation_deck.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl_"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from steam_ai.paths import ART_DIR, ROOT
from steam_ai.pipeline import Pipeline
from steam_ai.rerank import rerank

OUT_PPTX = ROOT / "docs" / "Presentasi_Steam_AI_Advisor.pptx"
CHART_DIR = Path(tempfile.mkdtemp(prefix="steam_deck_charts_"))

# Palet Warna (Steam Dark + Clean Executive Light)
C_DARK = RGBColor(0x17, 0x1A, 0x21)
C_NAVY = RGBColor(0x1B, 0x28, 0x38)
C_NAVY_CARD = RGBColor(0x23, 0x35, 0x4A)
C_BLUE = RGBColor(0x1B, 0x6C, 0xA8)
C_SKY = RGBColor(0x66, 0xC0, 0xF4)
C_GREEN = RGBColor(0x16, 0xA3, 0x4A)
C_LIME = RGBColor(0xA4, 0xD0, 0x07)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_LIGHT_BLUE = RGBColor(0xEB, 0xF5, 0xFF)
C_LIGHT_GREEN = RGBColor(0xEC, 0xFD, 0xF5)
C_LIGHT_RED = RGBColor(0xFE, 0xF2, 0xF2)
C_LIGHT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

FONT_MAIN = "Arial"

TEAM_NAME = "[Nama Kelompok]"
TEAM_MEMBERS = [
    "Muhammad Abdillah Naufal Hanif",
    "Muhammad Lutfi Amin Ghifarullah",
    "Sanjaya Wisnu",
    "Muhammad Ridwan Fauzi",
]


# ==============================================================================
# 1. GENERATE GRAFIK ASLI DARI ARTEFAK (220 DPI)
# ==============================================================================
def make_charts(rep: dict, ev: dict, summ: pd.DataFrame, rr_full: pd.DataFrame) -> dict[str, Path]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })
    paths: dict[str, Path] = {}

    # Chart 1: ML Model Comparison (NDCG@10 + Coverage)
    df_ml = pd.DataFrame(rep["final_test"]["10"]).sort_values("ndcg", ascending=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=220)
    colors = ["#1B6CA8" if "Hybrid baru" in m else ("#64748B" if "Popularitas" in m else "#94A3B8") for m in df_ml["model"]]
    bars = ax.barh(df_ml["model"], df_ml["ndcg"], xerr=df_ml["ndcg_ci"], color=colors,
                   edgecolor="none", height=0.65, capsize=3, error_kw={"ecolor": "#334155", "lw": 1.0})
    ax.set_xlim(0, 0.365)
    ax.set_xlabel("NDCG@10 pada Data Test (1.506 user, garis = CI 95%)", fontsize=9, color="#334155", fontweight="bold")
    ax.set_title("Perbandingan 10 Metode ML (K=10)", fontsize=11, color="#171A21", fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.2, colors="#1E293B")
    ax.tick_params(axis="x", labelsize=8, colors="#475569")
    for bar, r in zip(bars, df_ml.itertuples()):
        lbl = f" {r.ndcg:.3f} (Cov {r.coverage_pct:.0f}%)"
        ax.text(r.ndcg + r.ndcg_ci + 0.006, bar.get_y() + bar.get_height() / 2, lbl,
                va="center", fontsize=7.6, fontweight="bold" if "Hybrid baru" in r.model else "normal",
                color="#1B6CA8" if "Hybrid baru" in r.model else "#334155")
    fig.tight_layout()
    p1 = CHART_DIR / "chart_ml_comparison.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    paths["ml_comp"] = p1

    # Chart 2: Step-by-step Hybrid Ablation (Validation)
    df_ab = pd.DataFrame(rep["langkah_hybrid_validation"])
    short_names = ["Popularitas\n(acuan)", "H1. Hybrid\nlama (k=5)", "H2. Tuning\nalpha", "H3. CF\nk=1000", "H4. Skor\npenuh", "H5. Hybrid\n4 Komponen"]
    fig, ax = plt.subplots(figsize=(5.4, 3.1), dpi=220)
    cols_ab = ["#94A3B8", "#EF4444", "#F59E0B", "#3B82F6", "#3B82F6", "#16A34A"]
    bars = ax.bar(short_names, df_ab["ndcg"], yerr=df_ab["ndcg_ci"], color=cols_ab, width=0.58,
                  capsize=3, error_kw={"ecolor": "#334155", "lw": 1.0})
    ax.set_ylim(0, 0.34)
    ax.set_ylabel("NDCG@10 (Validation)", fontsize=8.5, color="#334155", fontweight="bold")
    ax.set_title("Perbaikan Bertahap Hybrid (H1 -> H5)", fontsize=10.5, color="#171A21", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=7.5, colors="#1E293B")
    ax.tick_params(axis="y", labelsize=8, colors="#475569")
    for bar, r in zip(bars, df_ab.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, r.ndcg + r.ndcg_ci + 0.008, f"{r.ndcg:.3f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E293B")
    fig.tight_layout()
    p2 = CHART_DIR / "chart_ml_ablation.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    paths["ml_ablation"] = p2

    # Chart 3: DL Model Comparison vs Public Benchmark
    df_dl = pd.DataFrame(ev["evaluation_table"])
    labels_dl = [
        "TF-IDF + LogReg\n(Pembanding Non-DL)",
        "1D-CNN\n(TextCNN)",
        "Bidirectional\nLSTM",
        "BiGRU +\nAttention",
        "Deep Residual NN\n(Model DL Dipakai)",
    ]
    x = np.arange(len(df_dl))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=220)
    b_acc = ax.bar(x - w / 2, df_dl["accuracy"] * 100, width=w, label="Accuracy (%)",
                   color=["#94A3B8", "#60A5FA", "#60A5FA", "#60A5FA", "#1B6CA8"])
    b_f1 = ax.bar(x + w / 2, df_dl["macro_f1"] * 100, width=w, label="Macro-F1 (×100)",
                  color=["#CBD5E1", "#93C5FD", "#93C5FD", "#93C5FD", "#16A34A"])
    ax.axhline(84.0, color="#DC2626", linestyle="--", lw=1.3, label="Benchmark Publik: Vanilla LSTM Acc (84,0%)")
    ax.axhline(78.0, color="#D97706", linestyle=":", lw=1.4, label="Benchmark Publik: Vanilla LSTM F1 (78,0)")
    ax.set_ylim(70, 96)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_dl, fontsize=7.6, color="#1E293B")
    ax.set_ylabel("Skor (% / ×100)", fontsize=8.5, color="#334155", fontweight="bold")
    ax.set_title("Perbandingan 5 Model Sentimen vs Benchmark Publik", fontsize=10.5, color="#171A21", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar in b_acc:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color="#1E293B", fontweight="bold")
    for bar in b_f1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color="#15803D", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.1, framealpha=0.92)
    fig.tight_layout()
    p3 = CHART_DIR / "chart_dl_models.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    paths["dl_models"] = p3

    # Chart 4: Refund-Risk Distribution (346 Games)
    counts = summ["refund_risk"].value_counts()
    cats = ["Low Risk\n(Aman)", "Medium Risk\n(Waspada)", "High Risk\n(Berisiko)"]
    vals = [int(counts.get("Low Risk", 0)), int(counts.get("Medium Risk", 0)), int(counts.get("High Risk", 0))]
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=220)
    bars = ax.barh(cats[::-1], vals[::-1], color=["#DC2626", "#D97706", "#16A34A"], height=0.55)
    ax.set_xlim(0, 305)
    ax.set_xlabel("Jumlah Game (dari 346 Game Hasil Scraping)", fontsize=8.5, color="#334155", fontweight="bold")
    ax.set_title("Distribusi Status Refund-Risk (Deep Residual NN)", fontsize=10, color="#171A21", fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.5, colors="#1E293B")
    total = sum(vals)
    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v} game ({v / total * 100:.1f}%)",
                va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    fig.tight_layout()
    p4 = CHART_DIR / "chart_risk_dist.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    paths["risk_dist"] = p4

    # Chart 5: Real Re-Ranking Before vs After for User 151603712
    # Select illustrative real games: top 4 promoted + top 2 demoted (Borderlands 2, Magicka)
    picked_names = [
        "Borderlands 2",
        "Magicka",
        "Portal 2",
        "Saints Row: The Third",
        "Half-Life 2",
        "Dishonored",
    ]
    sub = rr_full[rr_full["name"].isin(picked_names)].copy()
    sub["order"] = sub["name"].map({n: i for i, n in enumerate(picked_names)})
    sub = sub.sort_values("order", ascending=False)

    fig, ax = plt.subplots(figsize=(6.3, 3.45), dpi=220)
    y = np.arange(len(sub))
    h = 0.35
    ax.barh(y + h / 2, sub["ml_score"], height=h, label="Skor ML Awal", color="#94A3B8")
    bar_colors = ["#DC2626" if r == "High Risk" else "#16A34A" for r in sub["refund_risk"]]
    ax.barh(y - h / 2, sub["final_score"], height=h, label="Skor Akhir (ML + DL − Penalti)", color=bar_colors)
    ax.set_yticks(y)
    ax.set_yticklabels([
        f"{r.name}\n(#{r.rank_before} → #{r.rank_after}, {r.perubahan_rank:+d})" for r in sub.itertuples()
    ], fontsize=7.8, color="#1E293B")
    ax.set_xlim(0, 0.96)
    ax.set_xlabel("Skor (0,0 – 1,0)", fontsize=8.5, color="#334155", fontweight="bold")
    ax.set_title("Bukti Nyata Re-Ranking ML → DL (User ID 151603712)", fontsize=10.2, color="#171A21", fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for idx_y, r in enumerate(sub.itertuples()):
        ax.text(r.final_score + 0.015, idx_y - h / 2,
                f"{r.final_score:.2f} ({r.refund_risk})",
                va="center", fontsize=7.5, fontweight="bold",
                color="#DC2626" if r.refund_risk == "High Risk" else "#15803D")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)
    fig.tight_layout()
    p5 = CHART_DIR / "chart_rerank_before_after.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    paths["rerank"] = p5

    return paths


# ==============================================================================
# 2. HELPER LAYOUT SLIDE POWERPOINT (16:9 — 13.333 × 7.5 in)
# ==============================================================================
def set_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None,
             radius: float = 0.0, border_pt: float = 1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius > 0 else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    if radius > 0 and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius
    return shp


def add_text(slide, left, top, width, height, text: str, size: float = 14, bold: bool = False,
             color: RGBColor = C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_MAIN
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], size: float = 12.5,
                color: RGBColor = C_TEXT, bold_color: RGBColor = C_DARK, space_after: float = 7):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        r0 = p.add_run()
        r0.text = "▸ "
        r0.font.name = FONT_MAIN
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = C_BLUE
        if head:
            r1 = p.add_run()
            r1.text = head + (" " if body else "")
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = bold_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
    return tb


def add_header_footer(slide, section_tag: str, title: str, subtitle: str, page_num: int, total_pages: int):
    set_bg(slide, C_BG)
    # Top accent line
    add_rect(slide, 0, 0, 13.333, 0.08, C_BLUE)
    # Section pill
    pill = add_rect(slide, 0.6, 0.28, 3.1, 0.28, C_LIGHT_BLUE, border_color=C_SKY, radius=0.35, border_pt=0.75)
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = f"  {section_tag.upper()}"
    r.font.name = FONT_MAIN
    r.font.size = Pt(8.5)
    r.font.bold = True
    r.font.color.rgb = C_BLUE

    add_text(slide, 0.6, 0.62, 12.1, 0.46, title, size=23, bold=True, color=C_DARK)
    if subtitle:
        add_text(slide, 0.6, 1.07, 12.1, 0.34, subtitle, size=11.5, color=C_MUTED)

    # Subtle divider
    add_rect(slide, 0.6, 1.44, 12.13, 0.015, C_BORDER)

    # Footer
    add_rect(slide, 0, 7.12, 13.333, 0.38, C_WHITE, border_color=C_BORDER, border_pt=0.5)
    add_text(slide, 0.6, 7.17, 9.0, 0.26,
             f"PT Neuronworks Indonesia · ILT 5 — Tugas Besar Pelatihan AI  |  {TEAM_NAME}",
             size=9, color=C_MUTED)
    add_text(slide, 11.4, 7.17, 1.33, 0.26, f"{page_num} / {total_pages}",
             size=9.5, bold=True, color=C_BLUE, align=PP_ALIGN.RIGHT)


def add_kpi_card(slide, left, top, width, height, label: str, value: str, sub: str, accent: RGBColor = C_BLUE,
                 bg: RGBColor = C_WHITE):
    add_rect(slide, left, top, width, height, bg, border_color=C_BORDER, radius=0.06, border_pt=0.8)
    add_rect(slide, left, top, 0.08, height, accent)
    add_text(slide, left + 0.18, top + 0.12, width - 0.26, 0.26, label.upper(), size=8.5, bold=True, color=C_MUTED)
    add_text(slide, left + 0.18, top + 0.38, width - 0.26, 0.46, value, size=22, bold=True, color=accent)
    add_text(slide, left + 0.18, top + 0.86, width - 0.26, height - 0.94, sub, size=9.5, color=C_TEXT)


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text.strip()


# ==============================================================================
# 3. BANGUN 14 SLIDE PRESENTASI
# ==============================================================================
def build_deck() -> Path:
    rep = json.loads((ART_DIR / "recommender_report.json").read_text(encoding="utf-8"))
    ev = json.loads((ART_DIR / "dl_evaluation.json").read_text(encoding="utf-8"))
    summ = pd.read_parquet(ART_DIR / "game_sentiment_summary.parquet")

    pipe = Pipeline.load(use_cache=False)
    cands = pipe.rec.recommend(151603712, 30)
    rr_full = rerank(cands, pipe.store, 30)

    charts = make_charts(rep, ev, summ, rr_full)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 14

    # ------------------------------------------------------------------ SLIDE 1: COVER
    s = prs.slides.add_slide(blank)
    set_bg(s, C_DARK)
    add_rect(s, 0, 0, 13.333, 0.12, C_SKY)
    add_rect(s, 8.7, 0.12, 4.633, 7.38, C_NAVY)

    badge = add_rect(s, 0.75, 0.85, 5.2, 0.38, C_NAVY_CARD, border_color=C_SKY, radius=0.4, border_pt=1.0)
    tf = badge.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "  PT NEURONWORKS INDONESIA · ILT 5 · TUGAS BESAR AI"
    r.font.name = FONT_MAIN
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = C_SKY

    add_text(s, 0.75, 1.55, 7.6, 1.65,
             "Steam Sentiment-Aware\nGame Advisor &\nRefund-Risk Guard",
             size=38, bold=True, color=C_WHITE)
    add_text(s, 0.75, 3.65, 7.5, 0.85,
             "Satu Sistem AI Terintegrasi End-to-End: Hybrid Recommender (ML) →\n"
             "Deep Learning Sentiment Re-Ranking (DL) → Gemini RAG Advisor (GenAI)",
             size=15, color=RGBColor(0xCB, 0xD5, 0xE1))

    # 3 Pillar Badges
    pillars = [
        ("ML", "Hybrid 4-Komponen\nNDCG@10 0,285", C_SKY),
        ("DL", "Deep Residual NN\nAcc 88,88% (Beat BM)", C_LIME),
        ("GenAI", "Gemini 3.5 + RAG\nAnti-Halusinasi JSON", RGBColor(0xC0, 0x84, 0xFC)),
    ]
    for i, (tag, desc, col) in enumerate(pillars):
        x = 0.75 + i * 2.55
        add_rect(s, x, 4.85, 2.38, 1.15, C_NAVY_CARD, border_color=col, radius=0.08, border_pt=1.2)
        add_text(s, x + 0.16, 4.97, 2.0, 0.32, tag, size=14, bold=True, color=col)
        add_text(s, x + 0.16, 5.32, 2.1, 0.58, desc, size=10.5, color=C_WHITE)

    # Right panel: Team Info
    add_text(s, 9.15, 1.25, 3.7, 0.36, "DISUSUN OLEH", size=10.5, bold=True, color=C_SKY)
    add_text(s, 9.15, 1.65, 3.7, 0.52, TEAM_NAME, size=24, bold=True, color=C_WHITE)
    add_rect(s, 9.15, 2.28, 3.5, 0.03, C_SKY)

    for idx, name in enumerate(TEAM_MEMBERS):
        y = 2.62 + idx * 0.72
        add_rect(s, 9.15, y, 3.65, 0.56, C_DARK, border_color=C_NAVY_CARD, radius=0.08)
        add_rect(s, 9.15, y, 0.08, 0.56, C_LIME if idx % 2 == 0 else C_SKY)
        add_text(s, 9.36, y + 0.13, 3.35, 0.34, name, size=12, bold=True, color=C_WHITE)

    add_text(s, 9.15, 6.25, 3.65, 0.7,
             "Desember 2026\nPresentasi 20 Menit + Q&A 10 Menit",
             size=10.5, color=RGBColor(0x94, 0xA3, 0xB8))

    add_notes(s, """[Durasi: 0,5 menit]
Selamat pagi/siang Bapak/Ibu mentor dan rekan-rekan. Kami dari [Nama Kelompok] akan mempresentasikan solusi PoC sistem AI end-to-end: Steam Sentiment-Aware Game Advisor & Refund-Risk Guard.
Fokus utama sistem ini adalah menghubungkan 3 pilar — Machine Learning, Deep Learning, dan Generative AI — secara berantai agar saling melengkapi, bukan sekadar 3 proyek terpisah.""")

    # ------------------------------------------------------------------ SLIDE 2: MASALAH BISNIS & FDE
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "01 · Konteks Bisnis & FDE",
                      "Masalah Bisnis: Rekomendasi Klasik Buta terhadap Risiko Refund",
                      "Mengapa platform distribusi game (27.000+ katalog) butuh lapisan proteksi sentimen & penjelas AI.",
                      2, TOTAL)

    # 3 Pain points left
    add_rect(s, 0.6, 1.65, 6.1, 5.2, C_WHITE, border_color=C_BORDER, radius=0.04)
    add_text(s, 0.85, 1.85, 5.6, 0.36, "Tantangan di Platform Game Digital", size=15, bold=True, color=C_RED)
    add_bullets(s, 0.85, 2.32, 5.6, 4.3, [
        ("Information Overload (27.075 game):", "Pemain bingung memilih game relevan; rekomendasi populer saja hanya mencakup 1,1% katalog (monoton)."),
        ("Blindspot Data Historis (ML Saja):", "Collaborative Filtering hanya melihat jam main masa lalu — buta terhadap update buruk, Pay-to-Win, cheater, atau review bombing terbaru."),
        ("Biaya Refund & Churn Klien:", "Game populer seperti Borderlands 2, Trove, & Warface mengalami anjlok sentimen 25–42% dibanding rating historisnya."),
        ("Black-Box & Cold Start:", "User baru (tanpa riwayat) tidak terlayani, dan user tidak diberi alasan mengapa game cocok untuk spek PC-nya."),
    ], size=12, space_after=12)

    # Right: Solution & Business Value
    add_rect(s, 6.95, 1.65, 5.78, 2.75, C_NAVY, radius=0.04)
    add_text(s, 7.2, 1.85, 5.3, 0.36, "Nilai Bisnis Solusi Kami (PoC to Client)", size=15, bold=True, color=C_SKY)
    add_bullets(s, 7.2, 2.30, 5.3, 2.0, [
        ("Turunkan Risiko Refund:", "Deteksi otomatis 39 game High Risk & 54 Medium Risk sebelum ditawarkan ke user."),
        ("Tingkatkan Konversi & Retensi:", "Kombinasi personalisasi (NDCG +38% vs popularitas) + penjelasan spek PC & pro/kontra transparan."),
        ("Layani 100% Segmen User:", "Otomatis menangani user lama, riwayat tipis (1–2 game), hingga user baru (Cold Start)."),
    ], size=11.5, color=C_WHITE, bold_color=C_LIME, space_after=8)

    # Bottom right KPIs
    add_kpi_card(s, 6.95, 4.65, 2.78, 2.2, "Katalog & Interaksi", "27.075",
                 "Game Steam + 200.000 baris perilaku user (Kaggle nyata).", C_BLUE)
    add_kpi_card(s, 9.95, 4.65, 2.78, 2.2, "Data Scraping Nyata", "11.791",
                 "Ulasan pemain terbaru dari 346 game Steam (Bonus 1).", C_GREEN)

    add_notes(s, """[Durasi: 2 menit]
Dari sudut pandang Forward Deployed Engineer (FDE), sebelum bicara algoritma kita mulai dari masalah klien:
1. Katalog Steam punya 27.075 game — recommender populer biasa cuma menampilkan 1,1% game yang sama.
2. Kelemahan terbesar ML klasik adalah buta terhadap kondisi ulasan terbaru. Game yang dulu ratingnya tinggi bisa tiba-tiba kena review bombing, anticheat invasif, atau Pay-to-Win. Kalau tetap direkomendasikan di posisi #1, user kecewa lalu mengajukan refund.
3. Solusi kami menyatukan ML (personalisasi), DL (penjaga risiko refund dari ulasan teks nyata), dan GenAI+RAG (konsultan yang menjelaskan alasan & spek PC secara jujur).""")

    # ------------------------------------------------------------------ SLIDE 3: ARSITEKTUR ML -> DL -> GENAI
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "02 · Arsitektur Sistem Utuh",
                      "Satu Sistem Berantai: ML → DL → GenAI Saling Mengintervensi",
                      "Bukan tiga proyek terpisah yang ditempel — setiap tahap secara langsung mengubah atau membatasi input tahap berikutnya.",
                      3, TOTAL)

    # Top flow boxes
    boxes = [
        ("INPUT USER", "User ID (riwayat)\natau\nMulai Baru\n(Tag & Favorit)", C_NAVY, C_SKY, 0.6, 2.05),
        ("1. MACHINE LEARNING", "Hybrid Recommender\n3 Jalur Otomatis:\n• Hybrid (≥3 game)\n• Light (1–2 game)\n• Cold Start (0 game)\n→ Top-30 Kandidat", C_BLUE, C_WHITE, 3.05, 2.75),
        ("2. DEEP LEARNING", "Deep Residual NN\nSentiment + Refund Risk\n0,70·ML + 0,30·DL\n− Penalti Risiko\n→ Top-10 Final\n(Urutan Terkunci)", C_GREEN, C_WHITE, 6.20, 2.75),
        ("3. GenAI + RAG", "Indeks RAG 3.500 Game\n+ Gemini 3.5 Flash Lite\nValidasi JSON v3\nAnti-Halusinasi\n→ Ringkasan, Kartu,\n& Tanya Jawab", C_PURPLE, C_WHITE, 9.35, 3.35),
    ]
    for title_b, body_b, bg_c, head_c, x, w in boxes:
        add_rect(s, x, 1.75, w, 2.75, bg_c, radius=0.06)
        add_text(s, x + 0.16, 1.90, w - 0.32, 0.34, title_b, size=11, bold=True, color=head_c)
        add_rect(s, x + 0.16, 2.26, w - 0.32, 0.02, C_WHITE)
        add_text(s, x + 0.16, 2.38, w - 0.32, 2.0, body_b, size=10.8, color=C_WHITE)

    # Arrows
    for ax_x in (2.70, 5.85, 9.00):
        arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax_x), Inches(2.90), Inches(0.30), Inches(0.38))
        arr.fill.solid()
        arr.fill.fore_color.rgb = C_AMBER
        arr.line.fill.background()

    # Bottom: 3 Coupling Proofs
    add_text(s, 0.6, 4.75, 12.1, 0.32, "Mengapa Ketiganya Benar-Benar Terhubung (Tight Coupling)?",
             size=13.5, bold=True, color=C_DARK)
    couplings = [
        ("ML → DL (Intervensi Ranking)",
         "Output Top-30 dari ML tidak langsung ke user/LLM, melainkan dinilai ulang oleh model DL. Game bermasalah seperti Borderlands 2 (#2 → #22) otomatis didepak dari Top-10.",
         C_BLUE, C_LIGHT_BLUE),
        ("DL → GenAI (Bukti Nyata)",
         "Skor sentimen DL, status Refund Risk, perubahan peringkat (Δ rank), serta kutipan ulasan pro/kontra dari DL masuk langsung ke konteks RAG sebagai bukti penjelasan Gemini.",
         C_GREEN, C_LIGHT_GREEN),
        ("Kontrak Ketat Anti-Halusinasi",
         "GenAI HANYA bertugas menjelaskan daftar final yang terkunci — tidak boleh menambah game, mengubah urutan, atau mengarang FPS/harga (JSON divalidasi + fallback aman).",
         C_PURPLE, RGBColor(0xF5, 0xF3, 0xFF)),
    ]
    for i, (h, b, ac, bgc) in enumerate(couplings):
        x = 0.6 + i * 4.12
        add_rect(s, x, 5.15, 3.88, 1.78, bgc, border_color=ac, radius=0.06, border_pt=1.0)
        add_text(s, x + 0.16, 5.26, 3.56, 0.32, h, size=11.5, bold=True, color=ac)
        add_text(s, x + 0.16, 5.62, 3.56, 1.22, b, size=10.3, color=C_TEXT)

    add_notes(s, """[Durasi: 2 menit]
Slide ini menjawab syarat kunci tugas besar: ketiganya harus terhubung dalam satu sistem utuh.
- Tahap 1 (ML): Menyaring 27.000+ game menjadi 30 kandidat personal sesuai riwayat user (atau preferensi jika cold start).
- Tahap 2 (DL): Mengintervensi keputusan ML dengan menggabungkan 70% ML + 30% skor sentimen DL dikurangi penalti risiko (-0,22 High Risk, -0,08 Medium Risk). Urutan Top-10 langsung dikunci di sini.
- Tahap 3 (GenAI + RAG): Mengambil deskripsi, spek PC, dan kutipan ulasan hasil DL, lalu Gemini 3.5 Flash Lite menulis ringkasan, 3 sorotan, alasan tiap game, dan melayani Tanya Jawab dengan validasi JSON ketat.""")

    # ------------------------------------------------------------------ SLIDE 4: DATA & EDA
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "03 · Data Collection, EDA & Preprocessing",
                      "Data Nyata (Kaggle + Scraping Steam) & Temuan Kunci EDA",
                      "Setiap keputusan preprocessing dan evaluasi langsung lahir dari pola yang ditemukan saat EDA.",
                      4, TOTAL)

    # Top 4 KPIs
    add_kpi_card(s, 0.6, 1.62, 2.88, 1.38, "Perilaku User (Kaggle)", "200.000",
                 "Baris purchase & play (steam-200k.csv).", C_BLUE)
    add_kpi_card(s, 3.68, 1.62, 2.88, 1.38, "Katalog & Metadata", "27.075",
                 "Game, deskripsi, spek PC, tag & media.", C_NAVY)
    add_kpi_card(s, 6.76, 1.62, 2.88, 1.38, "Bonus 1: Scraping Nyata", "11.791",
                 "Ulasan Steam Community (346 game top).", C_GREEN, C_LIGHT_GREEN)
    add_kpi_card(s, 9.84, 1.62, 2.88, 1.38, "Sparsity Matriks", "99,83%",
                 "Sangat jarang -> jadi penentu desain ML.", C_AMBER)

    # Left: EDA ML -> Keputusan
    add_rect(s, 0.6, 3.22, 5.95, 3.68, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 0.85, 3.38, 5.45, 0.34, "Temuan EDA & Preprocessing — Machine Learning", size=13.5, bold=True, color=C_BLUE)
    add_bullets(s, 0.85, 3.78, 5.45, 3.0, [
        ("45% game dibeli tidak pernah dimainkan:", "Hanya baris `play` yang dipakai agar sinyal preferensi nyata (bukan sekadar beli saat diskon)."),
        ("Jam main sangat timpang (long-tail):", "1% interaksi teratas = 37% total jam → ditransformasi `log1p(hours)` agar outlier tidak mendominasi."),
        ("Normalisasi nama & merge (77% coverage):", "Penyelarasan nama unik antara `steam-200k` & `steam.csv` tanpa kebocoran data."),
        ("Protokol Split Anti-Leakage:", "Evaluasi pada user ≥3 game (1.506 user test); tuning hyperparameter khusus di split validation."),
    ], size=11, space_after=9)

    # Right: EDA DL -> Keputusan
    add_rect(s, 6.78, 3.22, 5.95, 3.68, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 7.03, 3.38, 5.45, 0.34, "Temuan EDA & Preprocessing — Deep Learning (Bonus 1)", size=13.5, bold=True, color=C_GREEN)
    add_bullets(s, 7.03, 3.78, 5.45, 3.0, [
        ("Scraping Nyata Steam Community:", "Mengatasi endpoint lama yang deprecated (Okt 2026) via `steamcommunity.com/app/<id>/homecontent/` lintas 5 filter."),
        ("Pembersihan Teks & Deduplikasi:", "11.791 ulasan mentah → 10.733 ulasan bersih (hapus URL, BBCode, karakter non-standar, duplikat)."),
        ("Ketimpangan Kelas (78,6% Positif):", "Dipakai `class_weight` + tuning threshold di validation + metrik utama **Macro-F1** (bukan Accuracy saja)."),
        ("Stratified Split (70 / 15 / 15):", "7.513 Train / 1.610 Validation / 1.610 Test — evaluasi test hanya dilakukan sekali di akhir."),
    ], size=11, space_after=9)

    add_notes(s, """[Durasi: 2 menit]
Kami menggunakan 100% data nyata: dua dataset real Steam dari Kaggle plus Bonus 1 yaitu 11.791 ulasan terbaru hasil scraping langsung dari Steam Community untuk 346 game top.
Temuan EDA langsung memandu keputusan teknis:
- Di sisi ML, 45% game yang dibeli ternyata tidak pernah dimainkan, sehingga kami hanya memakai perilaku `play` dan melakukan log1p pada jam main yang sangat timpang.
- Di sisi DL, karena 78,6% ulasan bernada positif (imbalanced), kami menerapkan class weight, threshold tuning di validation, dan memilih Macro-F1 sebagai metrik utama agar ulasan negatif tidak diabaikan.""")

    # ------------------------------------------------------------------ SLIDE 5: EKSPLORASI ML
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "04 · Modeling & Evaluasi — Machine Learning",
                      "Eksplorasi 10 Metode ML: Hybrid 4-Komponen Unggul Signifikan",
                      "Diukur pada 1.506 user data test (K=10, bootstrap CI 95%) — menggabungkan akurasi tinggi sekaligus keberagaman katalog.",
                      5, TOTAL)

    # Left: ML Comparison Chart
    add_rect(s, 0.6, 1.58, 6.75, 4.45, C_WHITE, border_color=C_BORDER, radius=0.04)
    s.shapes.add_picture(str(charts["ml_comp"]), Inches(0.68), Inches(1.66), width=Inches(6.58))

    # Bottom left takeaway strip
    add_rect(s, 0.6, 6.13, 6.75, 0.82, C_LIGHT_BLUE, border_color=C_BLUE, radius=0.05)
    add_text(s, 0.78, 6.20, 6.42, 0.68,
             "Pemenang ML — Hybrid Baru (Pop 0,2 · Content 0,2 · User-CF k=1000 0,2 · Item-CF biner 0,4):\n"
             "HitRate@10 = 58,2%  |  NDCG@10 = 0,285 ± 0,016  |  Coverage = 33,6% (30× lebih beragam dari Popularitas 1,1%)",
             size=10.2, bold=True, color=C_NAVY)

    # Right top: Ablation Chart
    add_rect(s, 7.55, 1.58, 5.18, 3.15, C_WHITE, border_color=C_BORDER, radius=0.04)
    s.shapes.add_picture(str(charts["ml_ablation"]), Inches(7.62), Inches(1.64), width=Inches(5.02))

    # Right bottom: 3 Automatic Routes
    add_rect(s, 7.55, 4.86, 5.18, 2.09, C_NAVY, radius=0.05)
    add_text(s, 7.75, 4.98, 4.8, 0.30, "3 Jalur Rekomendasi Otomatis (Production Routing)", size=11.5, bold=True, color=C_SKY)
    add_bullets(s, 7.75, 5.34, 4.8, 1.55, [
        ("≥ 3 game (Hybrid):", "0,2 Pop + 0,2 Content + 0,2 User-CF + 0,4 Item-CF."),
        ("1–2 game (Light):", "0,2 Pop + 0,2 Content + 0,6 User-CF (kalahkan hybrid di riwayat tipis)."),
        ("0 game (Cold Start):", "Populer × (0,1 + porsi tag cocok) + hybrid game favorit."),
    ], size=10.2, color=C_WHITE, bold_color=C_LIME, space_after=5)

    add_notes(s, """[Durasi: 2,5 menit]
Di sisi Machine Learning, kami tidak asal memilih algoritma — kami mengevaluasi 10 pendekatan secara ketat di data test (1.506 user) dengan bootstrap 95% confidence interval:
- SVD gagal (0,166) karena matriks interaksi terlalu sparse (99,83%).
- User-CF k=5 jeblok (0,066) karena sering kehabisan kandidat; menaikkan ke k=1000 melompatkan NDCG ke 0,256.
- Popularitas cukup akurat (0,206) tapi coverage cuma 1,1% (semua user dapat game yang sama).
- Hasil perbaikan bertahap H1→H5 menghasilkan Hybrid 4-Komponen dengan NDCG@10 tertinggi (0,285), HitRate@10 58,2%, dan Coverage 33,6%.
- Kami juga menerapkan 3 jalur otomatis (Hybrid, Light untuk 1–2 game, dan Cold Start) berdasarkan simulasi evaluasi.""")

    # ------------------------------------------------------------------ SLIDE 6: EKSPLORASI DL + BONUS 2
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "05 · Modeling & Evaluasi — Deep Learning (Bonus 2)",
                      "Eksplorasi 5 Model Sentimen: Deep Residual NN Lampaui Benchmark",
                      "Empat arsitektur Keras + 1 pembanding klasik diuji pada 10.733 ulasan Steam nyata (split stratified 70/15/15).",
                      6, TOTAL)

    # Left: DL Chart
    add_rect(s, 0.6, 1.58, 6.85, 4.25, C_WHITE, border_color=C_BORDER, radius=0.04)
    s.shapes.add_picture(str(charts["dl_models"]), Inches(0.68), Inches(1.66), width=Inches(6.68))

    # Bottom left honest note
    add_rect(s, 0.6, 5.95, 6.85, 1.00, C_LIGHT_AMBER, border_color=C_AMBER, radius=0.05)
    add_text(s, 0.78, 6.02, 6.5, 0.86,
             "Transparansi Ilmiah: Pada ~10 ribu ulasan, TF-IDF + Logistic Regression (F1 0,832) unggul tipis atas seluruh model DL.\n"
             "Deep Residual NN dipilih sebagai model DL terbaik (F1 0,8115, 3,3× lebih cepat dari BiLSTM, self-contained .keras) agar sistem siap scale saat data ulasan membesar ke ratusan ribu.",
             size=9.8, color=C_TEXT)

    # Right: Bonus 2 Highlight Box + Model Specs
    add_rect(s, 7.65, 1.58, 5.08, 2.75, C_LIGHT_GREEN, border_color=C_GREEN, radius=0.06, border_pt=1.4)
    add_text(s, 7.88, 1.72, 4.65, 0.34, "★ BONUS 2: MELAMPAUI BENCHMARK PUBLIK", size=11.5, bold=True, color=C_GREEN)
    add_text(s, 7.88, 2.12, 2.25, 0.55, "88,88%", size=26, bold=True, color=C_GREEN)
    add_text(s, 7.88, 2.66, 2.25, 0.52, "Test Accuracy\n(+4,88% vs Vanilla LSTM 84%)", size=9.5, color=C_TEXT)
    add_text(s, 10.25, 2.12, 2.35, 0.55, "0,8115", size=26, bold=True, color=C_BLUE)
    add_text(s, 10.25, 2.66, 2.35, 0.52, "Test Macro-F1\n(+0,0315 vs Vanilla LSTM 0,78)", size=9.5, color=C_TEXT)
    add_text(s, 7.88, 3.38, 4.65, 0.82,
             "Referensi Benchmark: Steam Reviews Sentiment Benchmarks (Kaggle andrewmvd/steam-reviews — TF-IDF+LR 82%, Vanilla LSTM 84% Acc / 0,78 Macro-F1).\n"
             "ROC-AUC Model Kita: 0,9066  |  Threshold optimal: 0,75",
             size=8.8, color=C_MUTED)

    # Right bottom: Architecture & Speed
    add_rect(s, 7.65, 4.50, 5.08, 2.45, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 7.88, 4.64, 4.65, 0.32, "Mengapa Deep Residual NN (TF-IDF Bigram)?", size=12, bold=True, color=C_DARK)
    add_bullets(s, 7.88, 5.02, 4.65, 1.85, [
        ("Arsitektur Keras Self-Contained:", "TextVectorization (n-gram 1–2, 20k vocab) tertanam di dalam `dl_sentiment_model.keras` — siap inferensi langsung."),
        ("Cepat untuk Produksi:", "10,23 ms / 100 ulasan (3,3× lebih cepat vs BiLSTM 34,1 ms; 6,9× vs BiGRU+Attention 70,7 ms)."),
        ("Unggul di Kelas DL:", "Mengalahkan TextCNN (0,793), BiLSTM (0,791), dan BiGRU+Attention (0,805) pada Val & Test Macro-F1."),
    ], size=10.2, space_after=6)

    add_notes(s, """[Durasi: 2,5 menit]
Untuk Deep Learning, kami membandingkan 4 arsitektur Keras (TextCNN, BiLSTM, BiGRU+Multi-Head Attention, dan Deep Residual NN) terhadap pembanding klasik TF-IDF + Logistic Regression.
Dua poin penting di sini:
1. Bonus 2 tercapai: Model DL pemenang kami (Deep Residual NN) mencapai Test Accuracy 88,88% dan Macro-F1 0,8115, mengalahkan benchmark publik Steam Reviews Vanilla LSTM (84,0% Acc / 0,780 Macro-F1) sekaligus 3,3x lebih cepat daripada BiLSTM.
2. Sebagai FDE yang jujur secara ilmiah, kami juga menampilkan bahwa di dataset 10k baris, Logistic Regression masih sedikit unggul — namun arsitektur Deep Residual NN memenuhi kebutuhan sistem DL dan jauh lebih scalable untuk ratusan ribu ulasan.""")

    # ------------------------------------------------------------------ SLIDE 7: REFUND-RISK GUARD & ML->DL
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "06 · Integrasi ML → DL (Refund-Risk Guard)",
                      "Sentiment-Aware Re-Ranking: Game Bermasalah Otomatis Turun",
                      "Skor akhir = 0,70 · ML + 0,30 · Sentimen DL − Penalti Risiko (High Risk −0,22 | Medium Risk −0,08).",
                      7, TOTAL)

    # Left top: Risk Distribution Chart
    add_rect(s, 0.6, 1.58, 5.45, 3.25, C_WHITE, border_color=C_BORDER, radius=0.04)
    s.shapes.add_picture(str(charts["risk_dist"]), Inches(0.68), Inches(1.65), width=Inches(5.28))

    # Left bottom: Rules card
    add_rect(s, 0.6, 4.98, 5.45, 1.97, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 0.82, 5.10, 5.05, 0.30, "Aturan Deteksi Refund Risk (346 Game Dinilai DL)", size=11.5, bold=True, color=C_DARK)
    add_bullets(s, 0.82, 5.45, 5.05, 1.42, [
        ("High Risk (39 game / 11,3%):", "Prob. positif DL < 0,55 ATAU anjlok ≥ 0,20 dari rating historis (mis. Trove -37%, Neverwinter -42%, Warface -29%)."),
        ("Medium Risk (54 game / 15,6%):", "Prob. positif DL < 0,72 ATAU turun ≥ 0,10 dari rasio historis."),
        ("Low Risk (253 game / 73,1%):", "Ulasan terbaru sehat & stabil; aman dipromosikan ke posisi teratas."),
    ], size=9.8, space_after=5)

    # Right top: Real Before vs After Chart
    add_rect(s, 6.25, 1.58, 6.48, 3.72, C_WHITE, border_color=C_BORDER, radius=0.04)
    s.shapes.add_picture(str(charts["rerank"]), Inches(6.32), Inches(1.65), width=Inches(6.32))

    # Right bottom: Real Impact Callout
    add_rect(s, 6.25, 5.44, 6.48, 1.51, C_LIGHT_RED, border_color=C_RED, radius=0.05)
    add_text(s, 6.46, 5.54, 6.1, 0.28, "Dampak Nyata pada User 151603712 (Pemain Skyrim, Fallout 4, L4D2)",
             size=11, bold=True, color=C_RED)
    add_text(s, 6.46, 5.86, 6.1, 1.00,
             "• Borderlands 2 (ML #2, skor 0,76) terdeteksi High Risk (drift anjlok) → otomatis turun 20 peringkat ke #22 (keluar dari Top-10!).\n"
             "• Magicka (ML #9) terdeteksi High Risk (54,6%) → turun 19 peringkat ke #28.\n"
             "• Penggantinya: Half-Life 2 (#10 → #6, DL 97%) & Dishonored (#12 → #8, DL 97%) naik menjadi rekomendasi yang jauh lebih aman.",
             size=9.8, color=C_TEXT)

    add_notes(s, """[Durasi: 2 menit]
Inilah bukti konkret mengapa sistem kami adalah satu kesatuan ML → DL yang nyata:
- Dari 346 game yang dinilai model DL, terdeteksi 39 game High Risk dan 54 Medium Risk (misalnya Trove turun 37%, Warface turun 29%).
- Lihat hasil asli pada User 151603712 di sebelah kanan: tanpa DL, Borderlands 2 ada di peringkat #2 dan Magicka di #9. Begitu DL aktif, keduanya terdeteksi High Risk dan otomatis terlempar keluar dari Top-10 (#22 dan #28), digantikan Half-Life 2 dan Dishonored yang punya sentimen 97%.""")

    # ------------------------------------------------------------------ SLIDE 8: GENAI + RAG
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "07 · Generative AI (RAG + Gemini 3.5 Flash Lite)",
                      "GenAI dengan Guardrail Ketat: Menjelaskan Tanpa Halusinasi",
                      "Indeks RAG 3.500 game + Gemini Interactions API (Api-Revision 2026-05-20) + validasi JSON otomatis & disk cache.",
                      8, TOTAL)

    # Left: Architecture & Guardrails
    add_rect(s, 0.6, 1.58, 5.85, 5.35, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 0.85, 1.75, 5.4, 0.34, "5 Lapisan Pengaman Produksi (src/steam_ai/genai.py)", size=13.5, bold=True, color=C_PURPLE)
    add_bullets(s, 0.85, 2.20, 5.4, 4.55, [
        ("1. Indeks RAG 3.500 Game (`rag_index.joblib`):", "Menggabungkan deskripsi, spesifikasi minimum PC, harga, skor ML+DL, dan maks. 2 kutipan positif + 2 negatif per game."),
        ("2. Kontrak Urutan Terkunci:", "LLM dilarang menambah game, mengganti daftar, atau mengubah ranking hasil ML+DL."),
        ("3. Validasi JSON v3 Ketat:", "Output wajib JSON (`ringkasan`, `tema`, `sorotan`, `rekomendasi`, `catatan_data`). Setiap `appid` karangan otomatis ditolak & diulang sekali."),
        ("4. Privasi & Disk Cache:", "User ID tidak pernah dikirim ke Gemini (hanya nama game/tag). Respons di-cache berbasis versi artefak + prompt (hemat biaya & latensi 0 dtk)."),
        ("5. Graceful Fallback & Fallback Model:", "Urutan model `gemini-3.5-flash-lite` → `3.8-flash` → `4-hydrogen`; jika offline/limit, aplikasi tetap tampil memakai templat aman."),
    ], size=10.8, space_after=10)

    # Right: 4 Live Gemini Scenarios Tested
    add_text(s, 6.72, 1.62, 6.0, 0.34, "4 Skenario Pengujian Live Gemini 3.5 Flash Lite (4/4 Lulus)",
             size=13, bold=True, color=C_DARK)
    scenarios = [
        ("1. Filter Spek Laptop (RAM 4–8GB)",
         "Gemini membaca angka RAM asli dari `steam_requirements_data.csv` (Garry's Mod 4GB, The Forest 4GB + GPU 8800GT) dan memperingatkan risiko lobby RCE di Portal 2.",
         C_BLUE),
        ("2. Penjelasan Transparan Refund Risk",
         "Menjelaskan secara jujur mengapa Trove (anticheat pihak ketiga invasif) & Warface (Pay-to-Win + hacking) turun peringkat meski skor ML-nya tinggi.",
         C_RED),
        ("3. Perbandingan Pro & Kontra Berbasis Ulasan",
         "Merangkum kelebihan Garry's Mod vs The Forest langsung dari kutipan ulasan pemain tanpa melebih-lebihkan.",
         C_GREEN),
        ("4. Uji Anti-Halusinasi (Di Luar Konteks)",
         "Saat ditanya 'Berapa FPS persis main The Forest di RTX 5090?', Gemini JUJUR menjawab data FPS tidak tersedia di konteks (tidak mengarang angka).",
         C_PURPLE),
    ]
    for i, (sh, sb, sc) in enumerate(scenarios):
        y = 2.06 + i * 1.24
        add_rect(s, 6.72, y, 6.0, 1.12, C_WHITE, border_color=C_BORDER, radius=0.05)
        add_rect(s, 6.72, y, 0.10, 1.12, sc)
        add_text(s, 6.95, y + 0.08, 5.65, 0.28, sh, size=10.8, bold=True, color=sc)
        add_text(s, 6.95, y + 0.37, 5.65, 0.70, sb, size=9.6, color=C_TEXT)

    add_notes(s, """[Durasi: 2 menit]
Di banyak demo GenAI, masalah terbesar saat dibawa ke klien adalah halusinasi, biaya API, dan privasi.
Kami menangani ketiganya secara terstruktur:
- RAG memuat 3.500 game (termasuk seluruh 346 game ber-skor DL) lengkap dengan spek PC dan kutipan ulasan nyata.
- Output Gemini divalidasi skema JSON-nya; jika ada appid asing yang tidak ada di daftar rekomendasi, langsung ditolak.
- User ID tidak pernah dikirim ke cloud LLM, dan hasilnya di-cache di disk.
- Di sebelah kanan adalah 4 skenario uji live menggunakan Gemini 3.5 Flash Lite (Interactions API 2026-05-20) — termasuk tes anti-halusinasi RTX 5090 yang berhasil dijawab jujur bahwa data tidak tersedia.""")

    # ------------------------------------------------------------------ SLIDE 9: REKAYASA SISTEM & TESTING
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "08 · Rekayasa Aplikasi & Quality Assurance",
                      "Arsitektur Modular, Aplikasi Streamlit 5 Halaman & 50+ Automated Tests",
                      "Pemisahan tegas antara Notebooks (R&D/Training) dan paket `src/steam_ai/` (Production Serving ringan tanpa TensorFlow).",
                      9, TOTAL)

    # Left: Architecture Table (Notebooks vs App)
    add_rect(s, 0.6, 1.62, 5.85, 3.35, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 0.85, 1.78, 5.4, 0.32, "Pemisahan R&D vs Produksi (Clean Engineering)", size=13, bold=True, color=C_BLUE)
    add_bullets(s, 0.85, 2.18, 5.4, 2.65, [
        ("Notebooks (Training & EDA):", "`Recommender_System2.ipynb`, `DL_Sentiment_Pipeline.ipynb`, `GenAI_RAG_Pipeline.ipynb` — sumber angka & artefak."),
        ("Artefak Terpisah (`artifacts/`):", "`recommender.joblib` (26 MB), `game_sentiment_summary.parquet` (311 KB), `rag_index.joblib` (5,6 MB), `dl_sentiment_model.keras`."),
        ("Paket Serving (`src/steam_ai/`):", "9 modul Python bersih + `pyproject.toml`. Runtime Streamlit tidak perlu TensorFlow → ringan & cepat di-deploy."),
        ("Visualisasi Interaktif (`docs/`):", "4 dokumen HTML interaktif untuk anggota tim & stakeholder non-teknis."),
    ], size=10.5, space_after=8)

    # Left bottom: 5 Pytest Suites
    add_rect(s, 0.6, 5.12, 5.85, 1.82, C_LIGHT_GREEN, border_color=C_GREEN, radius=0.05)
    add_text(s, 0.85, 5.24, 5.4, 0.30, "✓ 5 Suite Pengujian Otomatis Offline (`pytest` 100% Lolos)", size=11.5, bold=True, color=C_GREEN)
    add_text(s, 0.85, 5.58, 5.4, 1.28,
             "• `test_recommender_vs_notebook.py` — 100% identik dengan output notebook\n"
             "• `test_rerank_vs_notebook.py` — rumus re-ranking & penalti terverifikasi\n"
             "• `test_genai_pipeline.py` — 28 uji guard JSON, appid asing, cache, privasi\n"
             "• `test_qa.py` — 22 uji perluasan kueri ID→EN, RAG, & anti-halusinasi\n"
             "• `test_app.py` — 18 uji headless seluruh 5 halaman Streamlit (AppTest)",
             size=9.5, color=C_TEXT)

    # Right: 5 Streamlit Pages Map
    add_text(s, 6.72, 1.62, 6.0, 0.32, "5 Halaman Aplikasi Web Streamlit (`streamlit run app.py`)", size=13, bold=True, color=C_DARK)
    pages_info = [
        ("Beranda (`app.py`)", "Pilih User / Mulai Baru (Cold Start) → Jalur otomatis → Ringkasan GenAI + 3 Sorotan → 10 Kartu Game → Chatbot Tanya Jawab.", C_NAVY),
        ("1 · Recommender", "Uji User ID mentah (sebelum DL), tabel NDCG/HitRate/Coverage + CI 95%, perbaikan bertahap H1→H5, & grafik per jumlah game.", C_BLUE),
        ("2 · Sentimen DL", "Top-15 game paling berisiko, penjelajah kutipan ulasan per game, perbandingan 5 model, metrik Benchmark Publik, & distribusi 346 game.", C_GREEN),
        ("3 · GenAI & RAG", "Inspeksi prompt real-time (tanpa User ID), mesin pencari RAG TF-IDF, kontrak & skema JSON v3, serta arsip 4 uji live Gemini.", C_PURPLE),
        ("4 · Cold Start", "Demo interaktif pilih tag/game favorit, tangga 4 lapis fallback, & grafik evaluasi tag vs popularitas.", C_AMBER),
    ]
    for i, (pn, pd_txt, pc) in enumerate(pages_info):
        y = 2.04 + i * 0.99
        add_rect(s, 6.72, y, 6.0, 0.89, C_WHITE, border_color=C_BORDER, radius=0.05)
        add_rect(s, 6.72, y, 1.85, 0.89, pc, radius=0.05)
        add_text(s, 6.82, y + 0.25, 1.68, 0.42, pn, size=10.2, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_text(s, 8.68, y + 0.10, 3.92, 0.72, pd_txt, size=9.4, color=C_TEXT)

    add_notes(s, """[Durasi: 1,5 menit]
Dari sisi engineering, kami memisahkan notebook eksperimen dengan kode produksi di `src/steam_ai/`.
Keuntungan utamanya: aplikasi Streamlit tidak perlu memuat TensorFlow saat berjalan, sehingga ringan dan responsif.
Kami juga menulis 5 suite pengujian otomatis menggunakan pytest — termasuk uji parity antara kode produksi vs notebook (100% identik), 28 tes pengaman GenAI, 22 tes Tanya Jawab, dan 18 tes headless untuk memastikan seluruh 5 halaman Streamlit berjalan tanpa error.""")

    # ------------------------------------------------------------------ SLIDE 10: DEMO WALKTHROUGH
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "09 · Alur Video Demo Sistem",
                      "Demo End-to-End: Dari Input User hingga Penjelasan Natural AI",
                      "Empat alur utama yang diperagakan secara langsung pada aplikasi Streamlit (lihat Video Demo `.mp4`).",
                      10, TOTAL)

    demo_steps = [
        ("Skenario 1\nUser Berriwayat\n(ID: 151603712)",
         "• Jalur otomatis: Hybrid penuh (4 komponen).\n"
         "• DL menjatuhkan Borderlands 2 (#2→#22) & menaikkan Half-Life 2 (#10→#6) dan Dishonored (#12→#8).\n"
         "• Gemini menyusun ringkasan, tema, & 3 sorotan (Paling Cocok, Paling Ringan, Perlu Hati-hati).",
         C_BLUE),
        ("Skenario 2\nTanya Jawab AI\n(RAG Interaktif)",
         "• User bertanya bebas Bahasa Indonesia soal rekomendasi aktif atau seluruh katalog 3.500 game.\n"
         "• Kueri Indonesia diperluas ke istilah Inggris, mengambil fakta spek PC & kutipan ulasan asli.\n"
         "• Gemini menjawab terarah & jujur jika data tak ada.",
         C_PURPLE),
        ("Skenario 3\nUser Baru\n(Cold Start)",
         "• Mode 'Mulai baru': pilih tag favorit (Co-op, Survival) + game favorit (Portal 2).\n"
         "• Tetap melewati jalur penuh ML (Cold Start) → DL Re-Ranking → Ringkasan GenAI.\n"
         "• Game favorit otomatis dikecualikan dari hasil.",
         C_AMBER),
        ("Skenario 4\nTransparansi\n4 Halaman Audit",
         "• Menunjukkan evaluasi ML (CI 95%), bukti Bonus 2 DL vs Benchmark Publik, inspeksi prompt RAG v3, dan tangga fallback Cold Start.\n"
         "• Memudahkan klien & juri memverifikasi angka secara langsung.",
         C_GREEN),
    ]
    for i, (dh, db, dc) in enumerate(demo_steps):
        x = 0.6 + i * 3.08
        add_rect(s, x, 1.72, 2.90, 4.95, C_WHITE, border_color=C_BORDER, radius=0.06)
        add_rect(s, x, 1.72, 2.90, 1.15, dc, radius=0.06)
        add_text(s, x + 0.16, 1.84, 2.58, 0.92, dh, size=12.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 0.16, 3.05, 2.58, 3.45, db, size=10.3, color=C_TEXT)

    add_notes(s, """[Durasi: 2 menit — atau putar Video Demo Sistem di sini]
Sekarang kita masuk ke bagian demo sistem end-to-end. Di video demo yang kami lampirkan, terlihat 4 skenario utama:
1. User 151603712 dengan riwayat banyak → jalur Hybrid → DL re-ranking → ringkasan live Gemini & 10 kartu game.
2. Chatbot Tanya Jawab berbasis RAG yang menjawab pertanyaan spek PC & keluhan pemain.
3. Mode Mulai Baru (Cold Start) dengan pilihan tag & game favorit yang tetap diproteksi oleh DL dan dijelaskan GenAI.
4. Tur singkat 4 halaman breakdown untuk audit transparansi metrik.""")

    # ------------------------------------------------------------------ SLIDE 11: PEMENUHAN RUBRIK & BONUS
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "10 · Kepatuhan Kriteria Tugas Besar",
                      "Checklist Lengkap Persyaratan Wajib & Nilai Tambah (Bonus)",
                      "Pemetaan langsung terhadap seluruh ketentuan Tugas Besar Pelatihan AI PT Neuronworks Indonesia ILT 5.",
                      11, TOTAL)

    rows_rubric = [
        ("Satu Sistem Utuh (ML + DL + GenAI Terhubung)", "TERPENUHI", "Alur berantai ML (Top-30) → DL Re-Ranking (Top-10 terkunci) → GenAI RAG JSON v3.", C_GREEN),
        ("Eksplorasi & Alasan Pemilihan Model ML & DL", "TERPENUHI", "10 metode ML (CI 95% + ablation H1–H5) & 5 model sentimen (4 arsitektur Keras + LR).", C_GREEN),
        ("Metodologi Lengkap (Data → Eval → App)", "TERPENUHI", "EDA mendalam, preprocessing anti-leakage, modeling, evaluasi test, & Streamlit app + pytest.", C_GREEN),
        ("BONUS 1: Pakai Data Nyata (Hasil Scraping)", "TERPENUHI", "11.791 ulasan asli hasil scraping Steam Community (346 game) + data nyata Kaggle Steam.", C_BLUE),
        ("BONUS 2: Skor Lebih Tinggi dari Benchmark", "TERPENUHI", "Deep Residual NN: 88,88% Acc & 0,8115 F1 > Vanilla LSTM Publik (84,0% Acc / 0,780 F1).", C_BLUE),
        ("BONUS 3: Deployment Aplikasi Interaktif", "SIAP DEPLOY", "Aplikasi Streamlit 5 halaman ringan (tanpa TF saat runtime) — berjalan lokal & siap cloud.", C_AMBER),
    ]
    for i, (krit, stat, bukti, col) in enumerate(rows_rubric):
        y = 1.66 + i * 0.87
        add_rect(s, 0.6, y, 12.13, 0.76, C_WHITE, border_color=C_BORDER, radius=0.04)
        add_rect(s, 0.6, y, 0.10, 0.76, col)
        add_text(s, 0.85, y + 0.18, 4.35, 0.42, krit, size=11.5, bold=True, color=C_DARK)
        badge = add_rect(s, 5.30, y + 0.18, 1.55, 0.40, col, radius=0.35)
        tf = badge.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = stat
        r.font.name = FONT_MAIN
        r.font.size = Pt(9.5)
        r.font.bold = True
        r.font.color.rgb = C_WHITE
        add_text(s, 7.05, y + 0.15, 5.55, 0.50, bukti, size=10.2, color=C_TEXT)

    add_notes(s, """[Durasi: 1 menit]
Slide ini merangkum pemenuhan seluruh ketentuan tugas besar: mulai dari 3 komponen AI yang benar-benar terhubung, eksplorasi model yang ketat, metodologi lengkap, hingga pemenuhan nilai bonus berupa data scraping nyata dan skor DL yang melampaui benchmark publik.""")

    # ------------------------------------------------------------------ SLIDE 12: KETERBATASAN & ROADMAP FDE
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "11 · Kejujuran Engineering & Roadmap Produksi",
                      "Keterbatasan Saat Ini & Rencana Pengembangan Fase 2 ke Klien",
                      "Pendekatan FDE: transparan terhadap batasan PoC sambil menawarkan jalur implementasi produksi yang realistis.",
                      12, TOTAL)

    add_rect(s, 0.6, 1.65, 5.9, 5.2, C_WHITE, border_color=C_BORDER, radius=0.05)
    add_text(s, 0.85, 1.84, 5.4, 0.34, "Keterbatasan Jujur pada Tahap PoC", size=14, bold=True, color=C_AMBER)
    add_bullets(s, 0.85, 2.28, 5.4, 4.4, [
        ("Cakupan Sentimen DL (346 Game):", "Mencakup ~94% game di Top-10 rekomendasi; game sisanya otomatis memakai rasio historis dan ditandai 'Hanya data historis'."),
        ("Skala Data DL (~10k Ulasan):", "Di skala 10k, Logistic Regression masih sedikit unggul dari DL; DL menjadi jauh lebih kuat saat data mencapai 100k+ ulasan."),
        ("Evaluasi Offline (Split Acak):", "Dataset `steam-200k` tidak memiliki timestamp, sehingga evaluasi offline belum berbasis waktu (temporal split)."),
        ("Cold Start Berbasis Tag (+0,03 NDCG):", "Keunggulan atas popularitas masih moderat dan diuji lewat simulasi tag dari riwayat user."),
    ], size=11, space_after=11)

    add_rect(s, 6.83, 1.65, 5.9, 5.2, C_NAVY, radius=0.05)
    add_text(s, 7.08, 1.84, 5.4, 0.34, "Roadmap Produksi (PoC → Deal Klien)", size=14, bold=True, color=C_SKY)
    add_bullets(s, 7.08, 2.28, 5.4, 4.4, [
        ("Fase 1 (Minggu 1–2) — Cloud & Otomatisasi:", "Deploy ke Streamlit Cloud / Cloud Run + cron scraper mingguan untuk memperluas cakupan DL ke 5.000+ game aktif."),
        ("Fase 2 (Bulan 1–2) — Upgrade Model & Vector DB:", "Fine-tune DeBERTa/DistilBERT pada 100k+ ulasan multibahasa + upgrade RAG TF-IDF ke Dense Embedding (FAISS/pgvector)."),
        ("Fase 3 (Bulan 3) — A/B Testing & KPI Bisnis:", "Ukur dampak online nyata di sisi klien: penurunan Refund Rate, peningkatan Click-Through Rate (CTR), & durasi main."),
        ("MLOps & Monitoring:", "Alert otomatis untuk sentiment drift harian, pemantauan latensi & kuota Gemini API, serta retraining terjadwal."),
    ], size=11, color=C_WHITE, bold_color=C_LIME, space_after=11)

    add_notes(s, """[Durasi: 1,5 menit]
Sebagai FDE, klien akan jauh lebih percaya jika kita transparan soal batasan PoC sekaligus punya roadmap produksi yang jelas.
Kami mengakui cakupan DL baru 346 game, dataset belum punya timestamp, dan di 10k baris LR masih kompetitif. Untuk fase produksi, kami sudah memetakan 3 tahap konkret: otomatisasi scraper + cloud deploy, upgrade ke Transformer & Vector DB, serta A/B testing untuk mengukur penurunan Refund Rate klien secara langsung.""")

    # ------------------------------------------------------------------ SLIDE 13: PENUTUP
    s = prs.slides.add_slide(blank)
    set_bg(s, C_DARK)
    add_rect(s, 0, 0, 13.333, 0.12, C_LIME)

    add_text(s, 0.8, 1.45, 11.7, 0.50, "TERIMA KASIH", size=14, bold=True, color=C_SKY, align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 2.05, 11.7, 1.15,
             "Steam Sentiment-Aware Game Advisor\n& Refund-Risk Guard",
             size=34, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 1.5, 3.45, 10.3, 0.72,
             "Personalisasi ML  ·  Proteksi Risiko Refund DL  ·  Penjelasan Transparan GenAI + RAG",
             size=15, color=C_LIME, align=PP_ALIGN.CENTER)

    add_rect(s, 3.3, 4.45, 6.73, 1.75, C_NAVY, border_color=C_SKY, radius=0.08, border_pt=1.0)
    add_text(s, 3.5, 4.60, 6.33, 0.36, TEAM_NAME, size=14, bold=True, color=C_SKY, align=PP_ALIGN.CENTER)
    add_text(s, 3.5, 5.02, 6.33, 1.05,
             "Muhammad Abdillah Naufal Hanif  ·  Muhammad Lutfi Amin Ghifarullah\n"
             "Sanjaya Wisnu  ·  Muhammad Ridwan Fauzi",
             size=12, color=C_WHITE, align=PP_ALIGN.CENTER)

    add_text(s, 0.8, 6.55, 11.7, 0.45, "Silakan Ajukan Pertanyaan — Sesi Q&A (10 Menit)",
             size=14, bold=True, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)

    add_notes(s, """[Durasi: 0,5 menit]
Demikian presentasi dari kami [Nama Kelompok]. Sistem kami membuktikan bahwa penggabungan ML, DL, dan GenAI yang saling terhubung dapat menyelesaikan masalah bisnis nyata — bukan sekadar akurasi tinggi, tapi juga melindungi user dan klien dari risiko refund. Kami siap menerima pertanyaan di sesi Q&A.""")

    # ------------------------------------------------------------------ SLIDE 14: APPENDIX Q&A
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "Appendix · Persiapan Q&A (Cadangan Tim)",
                      "Bank Jawaban Cepat untuk 5 Pertanyaan Kritis Juri",
                      "Slide cadangan — buka hanya bila ditanyakan saat sesi Q&A 10 menit.",
                      14, TOTAL)

    qas = [
        ("Q1: Kenapa tetap pakai Deep Residual NN kalau TF-IDF + Logistic Regression lebih tinggi?",
         "Di 10k ulasan, model linear memang kuat & sangat cepat — kami laporkan secara jujur. Deep Residual NN dipilih sebagai model DL terbaik (melampaui TextCNN, BiLSTM, BiGRU+Attention & benchmark publik Vanilla LSTM +4,9% Acc), self-contained di 1 file .keras, dan siap scale saat data ulasan membesar ke ratusan ribu."),
        ("Q2: Mengapa tidak memakai SVD / Matrix Factorization di sisi ML?",
         "Kami sudah menguji SVD (5 komponen) di data test: NDCG@10 hanya 0,166 dan coverage 2,1% (kalah dari Popularitas 0,206). Penyebabnya matriks interaksi sangat sparse (99,83%) sehingga neighborhood CF dengan k besar (1000) + Item-CF biner jauh lebih akurat."),
        ("Q3: Bagaimana menjamin Gemini tidak berhalusinasi atau membuat biaya API membengkak?",
         "Ada 4 pengaman: (1) urutan Top-10 sudah dikunci sebelum masuk LLM, (2) skema JSON divalidasi & appid karangan ditolak otomatis, (3) disk cache per kombinasi input+versi artefak sehingga query ulang = 0 panggilan API, (4) jika API down, fallback templat tetap bekerja."),
        ("Q4: Bagaimana kalau user baru masuk tanpa riwayat main (Cold Start)?",
         "Sistem punya tangga fallback otomatis: 0 game → pilih tag/game favorit (Populer × kecocokan tag + hybrid favorit), 1–2 game → jalur Light (User-CF 0,6), ≥3 game → Hybrid penuh. Semuanya tetap melewati DL Re-Ranking dan GenAI Advisor."),
        ("Q5: Bagaimana mengukur keberhasilan (ROI) PoC ini kalau ditawarkan ke klien?",
         "Di produksi, KPI bisnisnya jelas: (1) penurunan Refund Rate pada game yang direkomendasikan, (2) peningkatan CTR & konversi pembelian dari kartu dengan penjelasan AI, dan (3) peningkatan katalog discovery (coverage 33,6% vs 1,1% populer saja)."),
    ]
    for i, (q, a) in enumerate(qas):
        y = 1.62 + i * 1.07
        add_rect(s, 0.6, y, 12.13, 0.96, C_WHITE, border_color=C_BORDER, radius=0.04)
        add_rect(s, 0.6, y, 0.09, 0.96, C_BLUE if i % 2 == 0 else C_PURPLE)
        add_text(s, 0.82, y + 0.06, 11.75, 0.28, q, size=10.5, bold=True, color=C_DARK)
        add_text(s, 0.82, y + 0.35, 11.75, 0.56, a, size=9.6, color=C_TEXT)

    add_notes(s, """Slide cadangan untuk sesi Q&A 10 menit. Semua angka di jawaban ini 100% sesuai hasil uji di notebook dan aplikasi Streamlit.""")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"BERHASIL: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {len(prs.slides)} slide)")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
