"""Lokasi folder proyek, dataset, dan artefak (dihitung dari letak file ini, bukan dari cwd)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset"
ART_DIR = ROOT / "artifacts"
