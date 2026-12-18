"""Memuat dan menyiapkan data untuk recommender.

Logika di sini sengaja SAMA dengan bagian 1-3 notebook Recommender_System2.ipynb
(hanya baris `play`, log1p jam main, merge nama dinormalisasi, satu baris per game),
termasuk urutan baris `items_df`, karena urutan itu menentukan hasil saat skor seri.
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA_DIR


def normalize_name(x: str) -> str:
    x = re.sub(r"[™®©]", "", x)
    x = unicodedata.normalize("NFKD", x)
    x = "".join(c for c in x if not unicodedata.combining(c))
    x = x.lower().replace("&", " and ")
    x = re.sub(r"[^a-z0-9 ]", "", x)
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def build_tables(data_dir: Path = DATA_DIR):
    """Kembalikan (items_df, inter, all_users).

    items_df : 1 baris = 1 game (urutan = indeks kolom matriks user x game)
    inter    : interaksi unik user-game (kolom userid, appid, hours_played_log, item, u)
    all_users: array userid terurut (indeks = baris matriks user x game)
    """
    raw = pd.read_csv(
        data_dir / "steam-200k.csv", header=None,
        names=["userid", "game_name", "behavior_name", "hours_played", "drop_column"],
    ).drop(columns="drop_column")
    df_play = raw[raw["behavior_name"] == "play"].drop(columns="behavior_name").copy()
    df_play["hours_played_log"] = np.log1p(df_play["hours_played"])

    df_steam = pd.read_csv(data_dir / "steam.csv").dropna(subset=["developer", "publisher"]).copy()
    df_desc = (
        pd.read_csv(data_dir / "steam_description_data.csv", usecols=["steam_appid", "short_description"])
        .drop_duplicates("steam_appid")
    )

    df_play["game_norm"] = df_play["game_name"].apply(normalize_name)
    df_steam["game_norm"] = df_steam["name"].apply(normalize_name)
    df_steam_unique = (
        df_steam[df_steam["game_norm"] != ""]
        .assign(n_ratings=lambda d: d["positive_ratings"] + d["negative_ratings"])
        .sort_values("n_ratings", ascending=False)
        .drop_duplicates("game_norm")
        .drop(columns="n_ratings")
    )

    merged = df_play.merge(df_steam_unique, on="game_norm", how="left")
    assert len(merged) == len(df_play), "jumlah baris berubah saat merge (ada duplikasi)"
    merged = merged.merge(df_desc, left_on="appid", right_on="steam_appid", how="left")
    assert len(merged) == len(df_play)

    merged["features"] = (
        (merged["genres"] + " " + merged["categories"] + " " + merged["steamspy_tags"]).str.replace(";", " ")
    )
    items_df = (
        merged.dropna(subset=["appid"])
        [["appid", "name", "genres", "categories", "steamspy_tags", "price", "short_description", "features"]]
        .drop_duplicates("appid")
        .reset_index(drop=True)
    )
    items_df["appid"] = items_df["appid"].astype(int)

    item_pos = {int(a): i for i, a in enumerate(items_df["appid"])}
    inter = (
        merged[["userid", "appid", "hours_played_log"]].dropna()
        .assign(appid=lambda d: d["appid"].astype(int))
        .groupby(["userid", "appid"], as_index=False)["hours_played_log"].max()
    )
    inter["item"] = inter["appid"].map(item_pos)
    all_users = np.sort(inter["userid"].unique())
    inter["u"] = inter["userid"].map({u: i for i, u in enumerate(all_users)})
    return items_df, inter, all_users
