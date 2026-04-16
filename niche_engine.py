"""
niche_engine.py
───────────────
Advanced feature engineering for Allegro Niche Hunter Dashboard.

Given the clean product-level DataFrame (from data_pipeline.load_and_clean_data),
this module computes strategic niche-level metrics and returns:

  • A niche-level summary DataFrame  (one row per keyword)
  • Helper functions for micro-view charts
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

# ── Polish stop words ────────────────────────────────────────────────────────
_POLISH_STOP = {
    "w", "z", "na", "do", "dla", "i", "oraz", "a", "o", "u", "po",
    "przez", "przy", "od", "ze", "za", "jak", "co", "że", "się",
    "nie", "to", "jest", "są", "ten", "ta", "te", "tego", "tej",
    "tych", "być", "się", "czy", "ale", "lub", "bo", "też", "już",
    "go", "jej", "jego", "ich", "pan", "pani", "cm", "mm", "szt",
    "l", "m", "g", "kg", "ml", "pc", "pcs", "set", "zestaw",
}

_WORD_RE = re.compile(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}")


# ── Helper: product-level GMV ─────────────────────────────────────────────────

def add_product_gmv(df: pd.DataFrame) -> pd.DataFrame:
    """Add Product_GMV and Emerging_Star columns to product-level df."""
    df = df.copy()
    df["Product_GMV"] = df["Price"].fillna(0) * df["Sales"].fillna(0)
    df["Emerging_Star_Score"] = df["Sales"] / (df["Rating_Count"].fillna(0) + 1)
    return df


# ── Canonical monopoly helper ─────────────────────────────────────────────────

def _monopoly_check(group: pd.DataFrame) -> tuple[bool, float]:
    total_gmv = group["Product_GMV"].sum()
    if total_gmv == 0:
        return False, 0.0
    top_gmv = group.groupby("Canonical_URL")["Product_GMV"].sum().max()
    share = top_gmv / total_gmv
    return share > 0.40, round(share, 4)


# ── Price tier helper ─────────────────────────────────────────────────────────

def get_price_tiers(kw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Assign each product to a price tier (Cheap / Mid / Premium) using the 33rd
    and 66th percentile price cuts.  Returns:
      - kw_df with a 'Price_Tier' column added
      - dict with GMV share per tier  {tier: share}
    """
    kw_df = kw_df.copy()
    prices = kw_df["Price"].dropna()
    if prices.nunique() < 3:
        kw_df["Price_Tier"] = "Mid"
        return kw_df, {"Cheap": 0.0, "Mid": 1.0, "Premium": 0.0}

    q33 = prices.quantile(0.33)
    q66 = prices.quantile(0.66)

    def _tier(p):
        if pd.isna(p):
            return "Unknown"
        if p <= q33:
            return "Cheap"
        if p <= q66:
            return "Mid"
        return "Premium"

    kw_df["Price_Tier"] = kw_df["Price"].apply(_tier)

    total_gmv = kw_df["Product_GMV"].sum()
    tier_gmv = kw_df.groupby("Price_Tier")["Product_GMV"].sum()
    share = {t: round(tier_gmv.get(t, 0) / max(total_gmv, 1), 4) for t in ("Cheap", "Mid", "Premium")}
    return kw_df, share


# ── N-gram insights ───────────────────────────────────────────────────────────

def get_ngram_insights(kw_df: pd.DataFrame, top_pct: float = 0.20) -> pd.Series:
    """
    Extract most frequent significant words from product titles of the top
    `top_pct` selling products within a niche.

    Returns a pd.Series  word → count,  sorted descending.
    """
    if kw_df.empty:
        return pd.Series(dtype=int)

    threshold = kw_df["Sales"].quantile(1 - top_pct)
    top_df = kw_df[kw_df["Sales"] >= threshold]

    if top_df.empty:
        top_df = kw_df

    titles = " ".join(top_df["Title"].dropna().str.lower().tolist())
    words = _WORD_RE.findall(titles)
    filtered = [w for w in words if w not in _POLISH_STOP and len(w) >= 3]
    counts = Counter(filtered)
    return pd.Series(counts).sort_values(ascending=False).head(30)


# ── Master niche metrics ──────────────────────────────────────────────────────

@st.cache_data(show_spinner="⚙️ Computing niche metrics…")
def compute_niche_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate product-level DataFrame into one row per Keyword with all
    strategic metrics.

    Parameters
    ----------
    df : clean product-level DataFrame from data_pipeline.load_and_clean_data()

    Returns
    -------
    niche_df : pd.DataFrame  with one row per keyword
    """
    df = add_product_gmv(df)

    records = []

    for kw, group in df.groupby("Keyword", sort=False):
        g = group.copy()
        n = len(g)
        if n == 0:
            continue

        volume = g["Volume"].iloc[0]  # same for all rows in group
        total_listings = n

        # ── Page 1 sub-group ──────────────────────────────────────────────────
        # All *demand* signals are computed from Page 1 only.
        # Page 2/3 listings have many zero-sale entries (Allegro shows them but
        # they are barely selling) and would collapse the median to 0 for
        # keywords scraped across multiple pages.
        page1 = g[g["Page"] == 1].copy()
        demand_g = page1 if not page1.empty else g  # fallback: use all pages

        # ── Basic demand aggregations (Page 1) ────────────────────────────────
        total_gmv = demand_g["Product_GMV"].sum()
        median_price = demand_g["Price"].median()
        avg_price = demand_g["Price"].mean()

        # Median sales — active sellers only (products with ≥1 sale).
        # Using all products (including dormant ones with Sales=0) collapses the
        # median to 0 for any niche where fewer than half the listings are selling,
        # which misrepresents niches that have real winners but lots of dead stock.
        active_sellers = demand_g[demand_g["Sales"] > 0]
        median_sales = active_sellers["Sales"].median() if len(active_sellers) > 0 else 0.0

        # Active Listing % — what fraction of page-1 products have any sales.
        # Low % = hard to break through Allegro's algorithm even with a good listing.
        active_listing_pct = round(len(active_sellers) / max(len(demand_g), 1), 4)

        # ── Emerging Star (Page 1) ────────────────────────────────────────────
        median_emerging_star = demand_g["Emerging_Star_Score"].median()

        # ── Monopoly (Page 1 GMV) ─────────────────────────────────────────────
        is_monopolized, top_url_share = _monopoly_check(demand_g)

        # ── Demand Depth — Page 1 vs Page 2 (uses full group intentionally) ───
        page1_sales = g[g["Page"] == 1]["Sales"].sum()
        page2_sales = g[g["Page"] == 2]["Sales"].sum()
        page_depth_ratio = round(page1_sales / (page2_sales + 1), 2)

        # ── Hidden Costs (Page 1 only) ────────────────────────────────────────
        n_page1 = len(page1)
        promoted_p1 = int(page1["Promoted"].sum())
        sponsored_p1 = int(page1["Sponsored"].sum())
        promoted_pct_p1 = promoted_p1 / max(n_page1, 1)
        high_hidden_cost = promoted_pct_p1 > 0.70

        # ── Price Tiers (Page 1 GMV) ──────────────────────────────────────────
        _, tier_share = get_price_tiers(demand_g)
        cheap_gmv_share = tier_share["Cheap"]
        mid_gmv_share = tier_share["Mid"]
        premium_gmv_share = tier_share["Premium"]

        # ── Max reviews among top-3 GMV products (Page 1) ────────────────────
        top3 = demand_g.nlargest(3, "Product_GMV")
        max_reviews_top3 = top3["Rating_Count"].max()
        if pd.isna(max_reviews_top3):
            max_reviews_top3 = 0

        # ((Median_Sales_P1 × Median_Price_P1 × Active_Listing_Pct) × 1000) /
        #   ((Sponsored_Page_1+1) × log10(Volume+2) × (Max_Reviews_Top3+1))
        # Note: We multiply by active_listing_pct to heavily penalize "dead" niches 
        # where only 1 or 2 sellers have any sales which inflated the median_sales * median_price factor
        numerator = (median_sales * median_price * active_listing_pct) * 1000
        denominator = (
            (sponsored_p1 + 1)
            * np.log10(volume + 2)
            * (max_reviews_top3 + 1)
        )
        niche_score = round(numerator / max(denominator, 1e-9), 2)

        # ── Smart Score Raw Metrics ───────────────────────────────────────────
        # D: Demand (log of total page 1 sales)
        raw_d = np.log1p(demand_g["Sales"].sum())
        
        # C: Supply/Competition (log of all products on Allegro)
        raw_c = np.log1p(volume)
        
        # E: Entrenchment (median of log of reviews on page 1)
        raw_e = np.median(np.log1p(demand_g["Rating_Count"].fillna(0)))
        
        # P: Paid Pressure (% of page 1 that is sponsored/promoted)
        raw_p = (promoted_p1 + sponsored_p1) / max(len(demand_g), 1)
        
        # M: Price Band Fit (% of page 1 in the 15-200 PLN sweet spot)
        raw_m = len(demand_g[(demand_g["Price"] >= 15) & (demand_g["Price"] <= 200)]) / max(len(demand_g), 1)

        records.append(
            {
                "Keyword": kw,
                "Volume": int(volume),
                "Total_Listings": total_listings,
                "Active_Listing_Pct": round(active_listing_pct, 4),
                "Total_GMV": round(total_gmv, 2),
                "Median_Price": round(median_price, 2) if not pd.isna(median_price) else 0,
                "Avg_Price": round(avg_price, 2) if not pd.isna(avg_price) else 0,
                "Median_Sales": round(median_sales, 2) if not pd.isna(median_sales) else 0,
                "Median_Emerging_Star": round(median_emerging_star, 4) if not pd.isna(median_emerging_star) else 0,
                "Is_Monopolized": is_monopolized,
                "Top_URL_GMV_Share": top_url_share,
                "Page_Depth_Ratio": page_depth_ratio,
                "Promoted_Pct_Page1": round(promoted_pct_p1, 4),
                "Sponsored_Page_1": sponsored_p1,
                "Promoted_Page_1": promoted_p1,
                "High_Hidden_Cost": high_hidden_cost,
                "Cheap_GMV_Share": cheap_gmv_share,
                "Mid_GMV_Share": mid_gmv_share,
                "Premium_GMV_Share": premium_gmv_share,
                "Max_Reviews_Top3": int(max_reviews_top3),
                "Niche_Score": niche_score,
                "Raw_D": raw_d,
                "Raw_C": raw_c,
                "Raw_E": raw_e,
                "Raw_P": raw_p,
                "Raw_M": raw_m,
            }
        )

    niche_df = pd.DataFrame(records)
    if not niche_df.empty:
        # ── Smart Score Normalization ──────────────────────────────────────────
        # Min-Max Normalization -> (X - min) / (max - min)
        # Prevents crash if all rows have the same value (max == min)
        for col, new_col in [("Raw_D", "Smart_D"), ("Raw_C", "Smart_C"), 
                             ("Raw_E", "Smart_E"), ("Raw_P", "Smart_P"), 
                             ("Raw_M", "Smart_M")]:
            col_min = niche_df[col].min()
            col_max = niche_df[col].max()
            if col_max > col_min:
                niche_df[new_col] = (niche_df[col] - col_min) / (col_max - col_min)
            else:
                niche_df[new_col] = 0.0
                
        # Compute final Smart Score:
        # Score = 100 * (0.35 D + 0.20 (1-C) + 0.15 (1-E) + 0.15 (1-P) + 0.15 M)
        niche_df["Smart_Score"] = 100 * (
            0.35 * niche_df["Smart_D"] +
            0.20 * (1 - niche_df["Smart_C"]) +
            0.15 * (1 - niche_df["Smart_E"]) +
            0.15 * (1 - niche_df["Smart_P"]) +
            0.15 * niche_df["Smart_M"]
        )
        niche_df["Smart_Score"] = niche_df["Smart_Score"].round(1)
        
        # Round sub-scores for cleaner display
        for col in ["Smart_D", "Smart_C", "Smart_E", "Smart_P", "Smart_M"]:
            niche_df[col] = niche_df[col].round(3)

        # Drop raw columns
        niche_df = niche_df.drop(columns=["Raw_D", "Raw_C", "Raw_E", "Raw_P", "Raw_M"])

        niche_df = niche_df.sort_values("Smart_Score", ascending=False).reset_index(drop=True)
    return niche_df


# ── Micro-view helpers ────────────────────────────────────────────────────────

def get_top_products(kw_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top-n products by Sales for the micro view table."""
    kw_df = add_product_gmv(kw_df)
    cols = [
        "Canonical_URL", "Title", "Price", "Sales", "Product_GMV",
        "Emerging_Star_Score", "Rating", "Rating_Count", "Sponsored", "Promoted",
    ]
    available = [c for c in cols if c in kw_df.columns]
    top = kw_df.nlargest(n, "Sales")[available].copy()
    top["Product_GMV"] = top["Product_GMV"].round(2)
    top["Emerging_Star_Score"] = top["Emerging_Star_Score"].round(3)
    top = top.reset_index(drop=True)
    top.index += 1
    return top


def get_page1_listing_types(kw_df: pd.DataFrame) -> dict:
    """
    For the pie chart: return counts of Organic / Promoted / Sponsored
    listings on Page 1.  A listing can be promoted without being sponsored.
    """
    p1 = kw_df[kw_df["Page"] == 1].copy()
    if p1.empty:
        return {"Organic": 0, "Promoted": 0, "Sponsored": 0}

    sponsored_cnt = int(p1["Sponsored"].sum())
    promoted_cnt = int((p1["Promoted"] & ~p1["Sponsored"]).sum())
    organic_cnt = int((~p1["Promoted"] & ~p1["Sponsored"]).sum())

    return {
        "Organic": organic_cnt,
        "Promoted": promoted_cnt,
        "Sponsored": sponsored_cnt,
    }
