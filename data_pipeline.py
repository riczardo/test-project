"""
data_pipeline.py
────────────────
ETL pipeline for Allegro Niche Hunter Dashboard.

Responsibilities
----------------
1. Load both CSVs.
2. Clean Polish-formatted numbers (price, rating).
3. Handle the "glued rating" scraping bug (rating > 5.0).
4. Extract canonical /oferta/ URLs from ad-redirect links.
5. Deduplicate per (Keyword, canonical_url) — prefer Sponsored / Promoted rows.
6. Merge scraped data with total_products on Keyword.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import streamlit as st

# ── Paths ────────────────────────────────────────────────────────────────────
_BASE = Path(__file__).resolve().parent / "data_analysys"
SCRAPED_PATH = _BASE / "scraped_data.csv"
TOTAL_PATH = _BASE / "total_products.csv"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _polish_float(series: pd.Series) -> pd.Series:
    """Replace commas with dots and coerce to float."""
    return (
        series.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"nan": np.nan, "": np.nan, "None": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )


def _clean_rating(raw: pd.Series) -> pd.Series:
    """
    Parse the Rating column and return a clean rating Series (0.0 – 5.0).

    Root cause of the "glued" bug
    ------------------------------
    The scraper concatenates trailing digits from the auction title onto the
    rating field.  Example: auction titled "Browser 100" with rating 4.97 gets
    recorded as "1004,97" instead of "4,97".

    Detection: after comma→dot conversion, any value > 5.0 is glued.

    Recovery (rating only):
        raw_str  = "1004,97"  →  after comma-replace  "1004.97"
        integer part  = "1004"
        decimal part  = "97"
        new_rating    = last digit of integer + "." + decimal  →  "4.97"

    The Rating Count column is always scraped SEPARATELY and is correct;
    we never attempt to recover it from the glued integer prefix.
    """
    raw_str = (
        raw.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"nan": np.nan, "": np.nan, "None": np.nan})
    )
    rating_float = pd.to_numeric(raw_str, errors="coerce")

    # Mask of rows whose parsed value exceeds the maximum possible rating.
    glued = rating_float > 5.0

    rating_clean = rating_float.copy()

    if glued.any():
        def _recover_rating(val: float) -> float:
            """Extract the real rating from a glued float."""
            s = f"{val:.2f}"        # e.g. "1004.97"
            dot = s.find(".")
            int_part = s[:dot]      # "1004"
            dec_part = s[dot + 1:] # "97"
            # Real rating = last digit of integer part + "." + decimal part
            recovered = float(int_part[-1] + "." + dec_part)
            return recovered if 0.0 <= recovered <= 5.0 else np.nan

        for idx in raw_str[glued].index:
            try:
                rating_clean.loc[idx] = _recover_rating(rating_float.loc[idx])
            except Exception:
                rating_clean.loc[idx] = np.nan

    return rating_clean


def _extract_canonical_url(url: str) -> str | None:
    """
    Return the canonical /oferta/ URL, stripping all tracking parameters.

    Two input forms handled:
    1. Organic:  https://allegro.pl/oferta/slug-12345?bi_s=...
    2. Ad:       https://allegro.pl/events/clicks?...&redirect=https%3A%2F%2F...

    The canonical form is always the base path without any query string.
    """
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parsed = urlparse(url)
        qs = parse_qs(parsed.query, keep_blank_values=False)

        # ── Ad link: extract the redirect value ──────────────────────────────
        if "redirect" in qs:
            raw_redirect = qs["redirect"][0]
            redirect_url = unquote(raw_redirect)
            # Strip query string from redirect URL
            return redirect_url.split("?")[0].rstrip("/")

        # ── Organic link: just strip query string ────────────────────────────
        base = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        return base.rstrip("/")

    except Exception:
        return None


def _load_total_products() -> pd.DataFrame:
    """Load total_products.csv and normalise keyword + volume."""
    df = pd.read_csv(TOTAL_PATH, dtype=str)
    # Rename columns defensively (handle 'Count' or 'Volume' header)
    col_map = {}
    for c in df.columns:
        lower = c.strip().lower()
        if lower == "keyword":
            col_map[c] = "Keyword"
        elif lower in ("count", "volume"):
            col_map[c] = "Volume"
        elif lower in ("status", "type"):
            col_map[c] = "Status"
    df = df.rename(columns=col_map)

    df["Keyword_lower"] = df["Keyword"].str.strip().str.lower()
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    # Some keywords appear twice (different capitalisation) — take the max volume
    df = (
        df.groupby("Keyword_lower", as_index=False)
        .agg(Volume=("Volume", "max"))
    )
    return df


# ── Main entry point ──────────────────────────────────────────────────────────

@st.cache_data(show_spinner="⏳ Loading and cleaning data…")
def load_and_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load, clean, deduplicate, and merge the two datasets.

    Returns
    -------
    df_clean : product-level DataFrame (one row per unique product per keyword)
    niche_totals : keyword-level DataFrame with Volume column
    """
    # ── 1. Load scraped data ──────────────────────────────────────────────────
    df = pd.read_csv(SCRAPED_PATH, dtype=str, low_memory=False)

    # Normalise column names (strip whitespace)
    df.columns = [c.strip() for c in df.columns]

    # ── 2. Clean Price ────────────────────────────────────────────────────────
    df["Price"] = _polish_float(df["Price"])

    # ── 3. Clean Rating / Rating Count ───────────────────────────────────────
    # _clean_rating only fixes the rating value; Rating Count is scraped
    # separately and is always correct — use it directly.
    df["Rating"] = _clean_rating(df["Rating"])
    df["Rating_Count"] = pd.to_numeric(
        df["Rating Count"].astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )

    # ── 4. Sales, Page ────────────────────────────────────────────────────────
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce").fillna(0).astype(int)
    df["Page"] = pd.to_numeric(df["Page"], errors="coerce").fillna(1).astype(int)

    # ── 5. Boolean columns ────────────────────────────────────────────────────
    for col in ("Sponsored", "Promoted"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper().isin(
                ("TRUE", "1", "YES", "T")
            )

    # ── 6. Keyword normalisation ──────────────────────────────────────────────
    df["Keyword"] = df["Keyword"].astype(str).str.strip()
    df["Keyword_lower"] = df["Keyword"].str.lower()

    # ── 7. Canonical URL ──────────────────────────────────────────────────────
    df["Canonical_URL"] = df["Link"].apply(_extract_canonical_url)

    # Drop rows where we couldn't determine a canonical URL
    df = df.dropna(subset=["Canonical_URL"])

    # ── 8. Deduplication ─────────────────────────────────────────────────────
    # Sort: Sponsored or Promoted first → keep first occurrence
    df["_priority"] = (df["Sponsored"] | df["Promoted"]).astype(int)
    df = df.sort_values("_priority", ascending=False)
    df = df.drop_duplicates(subset=["Keyword_lower", "Canonical_URL"], keep="first")
    df = df.drop(columns=["_priority"])

    # ── 9. Merge with total_products ──────────────────────────────────────────
    totals = _load_total_products()
    df = df.merge(totals[["Keyword_lower", "Volume"]], on="Keyword_lower", how="left")
    df["Volume"] = df["Volume"].fillna(1)  # fallback to 1 to avoid log(0)

    # ── 10. Final tidy-up ─────────────────────────────────────────────────────
    df = df.reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    return df, totals
