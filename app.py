"""
app.py
──────
Allegro Niche Hunter Dashboard — główny plik Streamlit (PL).

Uruchomienie:
    streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_pipeline import load_and_clean_data
from niche_engine import (
    add_product_gmv,
    compute_niche_metrics,
    get_ngram_insights,
    get_page1_listing_types,
    get_price_tiers,
    get_top_products,
)

# ── Konfiguracja strony ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Allegro Niche Hunter",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Stałe — opisy wskaźników (do tooltipów i pomocy) ─────────────────────────
HELP = {
    "niche_score": (
        "📐 **Wynik Niszy (Niche Score)**\n\n"
        "**Co to?** Główna metryka oceniająca atrakcyjność niszy. Wysoki wynik oznacza duży popyt przy niskiej konkurencji.\n\n"
        "**Formuła:** ((Mediana Sprzedaży × Mediana Ceny × Aktywne%) × 1000) / ((Sponsorowane_str1+1) × log10(Wolumen+2) × (Max_Recenzji_Top3+1))\n\n"
        "**Przykład:** Wynik `1000+` to rewelacyjna (lub nowa) nisza z małą konkurencją i dużą sprzedażą. Wynik `<50` to trudny, przesycony rynek (np. etui na telefony)."
    ),
    "total_gmv": (
        "💰 **Łączny GMV (Gross Merchandise Value)**\n\n"
        "**Co to?** Szacunkowa całkowita wartość rynku na stronie 1. Mówi Ci, ile pieniędzy 'kręci się' w tej niszy.\n\n"
        "**Formuła:** Σ (Cena × Sprzedaż) dla wszystkich produktów\n\n"
        "**Przykład:** GMV `50 000 PLN` oznacza, że sprzedawcy na 1 stronie generują łącznie tyle obrotu miesięcznie. Duży GMV to dowód, że na ten produkt jest realny popyt."
    ),
    "emerging_star": (
        "⭐ **Indeks Wschodzących Gwiazd**\n\n"
        "**Co to?** Wskazuje nisze, gdzie produkty sprzedają się bardzo szybko pomimo posiadania małej liczby opinii.\n\n"
        "**Formuła:** mediana(Sprzedaż / (Liczba_Recenzji + 1))\n\n"
        "**Przykład:** Indeks `2.5` oznacza, że na każdą zostawioną recenzję przypada 2.5 sprzedaży. Wysoki wynik (>1.0) to sygnał, że klienci kupują chętnie i nie wymagają setek opinii, by zaufać ofercie."
    ),
    "monopoly": (
        "⚠️ **Wykrycie Monopolu**\n\n"
        "**Co to?** Flaga ostrzegawcza. Sprawdza czy jeden sprzedawca nie zdominował całkowicie danej niszy.\n\n"
        "**Formuła:** Prawda, jeśli jeden produkt generuje >40% łącznego GMV na pierwszej stronie.\n\n"
        "**Przykład:** Status `Tak ⚠️` oznacza, że jeden lider zgarnia większość zysków. Tobie zostaną resztki. Lepiej szukać nisz ze statusem `Nie ✅`."
    ),
    "page_depth": (
        "📄 **Wskaźnik Głębokości Popytu**\n\n"
        "**Co to?** Mierzy, czy popyt skupia się tylko na liście Top 50, czy klienci w tej niszy przeglądają też kolejne strony ofert.\n\n"
        "**Formuła:** Sprzedaż_Str1 / (Sprzedaż_Str2 + 1)\n\n"
        "**Przykład:** Wynik `2.0×` oznacza głęboki popyt (można zarabiać z 2 strony!). Jednak wynik `50.0×` oznacza twardy mur: kupujący klikają tylko to, co jest na samej górze pierwszej strony."
    ),
    "hidden_costs": (
        "🏷️ **Ukryte Koszty Rynku (Promowane Oferty)**\n\n"
        "**Co to?** Pokazuje jak duża część pierwszej strony jest zdominowana przez płatne, promowane oferty (Allegro Ads, wyróżnienia).\n\n"
        "**Formuła:** Liczba_Promowanych_Str1 / Wszystkie_Oferty_Str1 × 100%\n\n"
        "**Przykład:** Wynik `85%` oznacza, że większość ofert żeby tam być, musi płacić za Allegro Ads. To trudne środowisko dla początkujących z małym budżetem."
    ),
    "price_tiers": (
        "💎 **Segmenty Cenowe (Premium Gap)**\n\n"
        "**Co to?** Pokazuje rozkład pieniędzy na rynku pomiędzy produkty Tanie, Średnie i Premium.\n\n"
        "**Formuła:** Dzieli produkty na 3 segmenty (tercyle cenowe) i sprawdza % udział w zyskach (GMV).\n\n"
        "**Przykład:** Jeśli segment Tanie ma 80% rynku, będziesz musiał konkurować ceną. Jeśli Premium ma mało ofert ale generuje 40% zysków, stworzyła się tzw. 'luka premium' na droższy produkt."
    ),
    "volume": (
        "📦 **Wolumen (Liczba Ofert)**\n\n"
        "**Co to?** Całkowita liczba wszystkich ofert dostępnych na Allegro pod danym słowem kluczowym.\n\n"
        "**Źródło:** Zewnętrzny plik `total_products.csv`.\n\n"
        "**Przykład:** Wolumen `120 000` to ogromna konkurencja i ciężki rynek. Wolumen `2 500` przy dużym GMV to idealna nisza z małą podażą a dużym popytem."
    ),
    "sponsored_p1": (
        "📢 **Sponsorowane na Str. 1**\n\n"
        "**Co to?** Dokładna liczba ofert oznaczonych fizycznie jako 'Sponsorowane' przez Allegro Ads.\n\n"
        "**Formuła:** Suma ofert typu Sponsorowane.\n\n"
        "**Przykład:** `15` oznacza dużą aktywność reklamową dużych firm. `2` oznacza, że można łatwo i tanio wskoczyć na pierwszą stronę, a nawet wybić się organicznie."
    ),
    "median_sales": (
        "📊 **Mediana Sprzedaży**\n\n"
        "**Co to?** Środkowa wartość sprzedaży w niszy dla aktywnych ofert. Jest lepsza niż standardowa średnia, bo nie zawyżają jej giganci.\n\n"
        "**Formuła:** Mediana ilości sprzedanych sztuk zebranych ze scrapingu.\n\n"
        "**Przykład:** Mediana `45` oznacza, że statystyczny, typowy sprzedawca w tej niszy sprzedaje 45 sztuk miesięcznie."
    ),
    "median_price": (
        "💵 **Mediana Ceny**\n\n"
        "**Co to?** Środkowa cena produktów na pierwszej stronie w danej niszy.\n\n"
        "**Formuła:** Mediana z kolumny Price zebrana dla danej niszy.\n\n"
        "**Przykład:** `149.99 PLN` to typowy punkt cenowy (sweet-spot) w jaki celują sprzedawcy w tej kategorii. Wejście z ofertą za 450 PLN w tej samej niszy może być ryzykowne."
    ),
    "active_listing_pct": (
        "📦 **Aktywne% Str. 1**\n\n"
        "**Co to?** Odsetek sprzedawców na pierwszej stronie, którzy wykazali jakąkolwiek sprzedaż.\n\n"
        "**Formuła:** (Wszystkie oferty ze Sprzedażą > 0) / (Wszystkie oferty na Str. 1)\n\n"
        "**Przykład:** Wynik `10%` to tzw. \"martwa kategoria\" (np. 1 sprzedawca zgarnia cały traffic). Szukaj wyników `>60%`, co oznacza, że większość sprzedawców na 1 stronie generuje zyski."
    ),
    "high_hidden_costs": (
        "🔴 **Wys. Koszt? (Wysokie Koszty Reklamowe)**\n\n"
        "**Co to?** Flaga ostrzegająca przed kategoriami zdominowanymi przez płatne wyróżnienia Allegro Ads.\n\n"
        "**Formuła:** Status na 'Tak', jeśli odsetek promowanych ofert (Promowane%) na pierwszej stronie przekracza 50স্থল%.\n\n"
        "**Przykład:** Flaga `Tak 🔴` oznacza, że organiczne wybicie się bez płacenia prowizji promocyjnej będzie tu niezwykle trudne. Omijaj takie nisze na start."
    ),
    "smart_score": (
        "🧠 **Smart Score (JungleScout Style)**\n\n"
        "**Co to?** Alternatywny system oceniania nisz skupiony na 'okazji' rynkowej (opportunity). Ważona suma z 5 znormalizowanych (0-1) wskaźników.\n\n"
        "**Formuła:** `100 × (0.35 D + 0.20 (1-C) + 0.15 (1-E) + 0.15 (1-P) + 0.15 M)`\n\n"
        "**Przykład:** Wynik `>80` to złoty graal: gigantyczny popyt (D), brak konkurencji (C), łatwo się przebić (E, P) i świetne ceny (M)."
    ),
    "smart_d": (
        "📈 **D (Demand / Popyt) [0-1]**\n\n"
        "**Co to?** Jak dużo sprzedaje się w tej niszy na pierwszej stronie.\n\n"
        "**Formuła:** `Znormalizowany log(1 + Suma_Sprzedaży_Str1)`\n\n"
        "**Przykład:** Wynik `1.0` oznacza, że to najlepiej sprzedająca się nisza w Twojej bazie. `0.0` oznacza kompletną martwotę w sprzedaży."
    ),
    "smart_c": (
        "🛒 **C (Supply/Competition) [0-1]**\n\n"
        "**Co to?** Jak duża jest całkowita konkurencja (podaż) na całym Allegro dla tej frazy.\n\n"
        "**Formuła:** `Znormalizowany log(1 + Wolumen_Całkowity)`\n\n"
        "**Przykład:** Wynik `1.0` oznacza gigantyczną ilość ofert dla tego słowa. Do Smart Score brana jest odwrotność (1-C), bo im więcej ofert (Supply), tym gorzej."
    ),
    "smart_e": (
        "🧱 **E (Entrenchment / Beton) [0-1]**\n\n"
        "**Co to?** Jak mocno 'zabetonowana' jest pierwsza strona przez starych, wielkich sprzedawców z tysiącami opinii.\n\n"
        "**Formuła:** `Znormalizowana mediana z log(ilość recenzji dla Str. 1)`\n\n"
        "**Przykład:** `1.0` oznacza rynek z ogromną barierą wejścia (giganci). Do Smart Score dodajemy (1-E), bo nowym graczom opłaca się niski wskaźnik Betonu."
    ),
    "smart_p": (
        "💸 **P (Paid Pressure / Reklamy) [0-1]**\n\n"
        "**Co to?** Jak dużo ofert na pierwszej stronie jest kupionych przez reklamy (Ads/Wyróżnienia).\n\n"
        "**Formuła:** `Znormalizowany odsetek (Sponsorowane + Promowane) / Wszystkie_Str1`\n\n"
        "**Przykład:** `1.0` oznacza, że praktycznie wszyscy płacą za pozycję na pierwszej stronie. To niszczy darmowe SEO. Do Smart_Score bierzemy (1-P)."
    ),
    "smart_m": (
        "🎯 **M (Price Fit / Monetization) [0-1]**\n\n"
        "**Co to?** Jak bardzo nisza wpasowuje się w idealny do e-commerce przedział cenowy 15–200 PLN.\n\n"
        "**Formuła:** `Znormalizowany odsetek produktów w cenie od 15 do 200 PLN na pierwszej stronie.`\n\n"
        "**Przykład:** Wynik `1.0` oznacza, że niemal każdy kupowany produkt kosztuje tyle, żeby łatwo było wygenerować zyskowną marżę i darmową wysyłkę (Smart)."
    ),
}

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f0f1a 0%, #1a1a2e 100%);
        border-right: 1px solid #2d2d4e;
    }
    section[data-testid="stSidebar"] * { color: #e0e0f0 !important; }
    section[data-testid="stSidebar"] .stSlider > div > div { background: #3d3d7a; }

    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    .kpi-card {
        background: linear-gradient(135deg, #16213e 0%, #0f3460 100%);
        border: 1px solid #e94560;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        text-align: center;
        position: relative;
    }
    .kpi-label {
        font-size: 0.72rem; font-weight: 600; color: #a0a0c0;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.4rem;
        cursor: help;
    }
    .kpi-value { font-size: 1.8rem; font-weight: 700; color: #ffffff; line-height: 1.1; }
    .kpi-sub   { font-size: 0.75rem; color: #a0a0c0; margin-top: 0.3rem; }
    .kpi-warn  { color: #ff6b6b !important; }
    .kpi-good  { color: #6bffb8 !important; }

    .section-header {
        font-size: 1.05rem; font-weight: 600; color: #e0e0ff;
        border-left: 3px solid #e94560;
        padding-left: 0.6rem; margin: 1.4rem 0 0.2rem 0;
    }
    .section-desc {
        font-size: 0.8rem; color: #7a7aaa; margin-bottom: 0.8rem; padding-left: 0.9rem;
    }

    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
    button[data-baseweb="tab"] { font-weight: 600; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #e94560 !important; }

    .info-box {
        background: rgba(30, 30, 60, 0.7); border: 1px solid #3d3d7a;
        border-radius: 8px; padding: 0.8rem 1rem; margin-bottom: 0.8rem;
        font-size: 0.82rem; color: #c0c0e0; line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Ładowanie danych ───────────────────────────────────────────────────────────
df_clean, _ = load_and_clean_data()
df_clean = add_product_gmv(df_clean)
niche_df = compute_niche_metrics(df_clean)

# ── Session state (Feature 1 — quick-pick navigation) ────────────────────────
if "selected_kw" not in st.session_state:
    st.session_state["selected_kw"] = None


# ── Pasek boczny ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Niche Hunter")
    st.caption("Twoje narzędzie do analizy rynku Allegro")
    st.markdown("---")
    st.markdown("### 🎛️ Filtry")

    if not niche_df.empty:
        price_min_global = float(niche_df["Median_Price"].min())
        price_max_global = float(niche_df["Median_Price"].max())
        price_range = st.slider(
            "Mediana Ceny (PLN)",
            min_value=price_min_global,
            max_value=price_max_global,
            value=(price_min_global, price_max_global),
            step=1.0,
            help=HELP["median_price"],
        )
        max_sponsored = st.slider(
            "Maks. Sponsorowane (Str. 1)",
            min_value=0,
            max_value=50,
            value=18,
            step=1,
            help=HELP["sponsored_p1"],
        )
        min_niche_score = st.number_input(
            "Minimalny Wynik Niszy",
            min_value=0.0,
            value=0.0,
            step=0.5,
            format="%.1f",
            help=HELP["niche_score"],
        )
        exclude_monopolies = st.checkbox(
            "Wyklucz Zmonopolizowane Nisze",
            value=False,
            help=HELP["monopoly"],
        )
    else:
        st.warning("Brak danych nisz.")

    st.markdown("---")
    st.markdown(
        "<small style='color:#b0b0b0;'>Pipeline danych: Allegro Scraper <b>v3</b><br>"
        "© 2026 Niche Hunter Dashboard</small>",
        unsafe_allow_html=True,
    )


# ── Zakładki ──────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(
    ["📊 Widok Makro — Ranking Nisz", "🔬 Widok Mikro — Analiza Szczegółowa"]
)


# ═══════════════════════════════════════════════════════════════════════════════
# ZAKŁADKA 1 — RANKING NISZ
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        "<h1 style='color:#e0e0ff; font-size:1.8rem; margin-bottom:0.2rem;'>"
        "🏆 Ranking Nisz</h1>"
        "<p style='color:#8080a0; margin-top:0; font-size:0.9rem;'>"
        "Posortowane malejąco według Wyniku Niszy — im wyżej, tym lepsza okazja</p>",
        unsafe_allow_html=True,
    )

    if niche_df.empty:
        st.error("⚠️ Nie udało się obliczyć danych nisz. Sprawdź czy pliki CSV są na swoim miejscu.")
    else:
        # ── Filtry ────────────────────────────────────────────────────────────
        filtered = niche_df.copy()
        filtered = filtered[
            (filtered["Median_Price"] >= price_range[0])
            & (filtered["Median_Price"] <= price_range[1])
        ]
        filtered = filtered[filtered["Sponsored_Page_1"] <= max_sponsored]
        filtered = filtered[filtered["Niche_Score"] >= min_niche_score]
        if exclude_monopolies:
            filtered = filtered[~filtered["Is_Monopolized"]]

        filtered = filtered.sort_values("Niche_Score", ascending=False).reset_index(drop=True)
        filtered.index += 1

        # ── Karty KPI (podsumowanie) ──────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        total_gmv_all = filtered["Total_GMV"].sum()
        avg_score = filtered["Niche_Score"].mean()
        monopolized_pct = filtered["Is_Monopolized"].mean() * 100

        with c1:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label" title="Liczba nisz widocznych po zastosowaniu filtrów paska bocznego.">'
                f'Liczba Nisz</div>'
                f'<div class="kpi-value">{len(filtered)}</div>'
                f'<div class="kpi-sub">po zastosowaniu filtrów</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label" title="Łączny GMV wszystkich przefiltrowanych nisz. '
                f'GMV = suma (Cena × Sprzedaż) dla każdego produktu.">'
                f'Łączny GMV Rynku</div>'
                f'<div class="kpi-value">PLN {total_gmv_all:,.0f}</div>'
                f'<div class="kpi-sub">suma szacowanych przychodów</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label" title="Średni Wynik Niszy we wszystkich przefiltrowanych niszach.">'
                f'Śr. Wynik Niszy</div>'
                f'<div class="kpi-value">{avg_score:,.1f}</div>'
                f'<div class="kpi-sub">średnia przefiltrowanych nisz</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with c4:
            cls = "kpi-warn" if monopolized_pct > 30 else "kpi-good"
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label" title="Odsetek nisz, gdzie jeden produkt generuje ponad 40% łącznego GMV.">'
                f'Zmonopolizowane Nisze</div>'
                f'<div class="kpi-value {cls}">{monopolized_pct:.0f}%</div>'
                f'<div class="kpi-sub">jeden URL > 40% GMV</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Legenda kolumn ─────────────────────────────────────────────────────
        with st.expander("ℹ️ Co oznaczają kolumny tabeli? (kliknij aby rozwinąć)"):
            st.markdown("""
| Kolumna | Znaczenie |
|---|---|
| **Wynik** | Główna miara atrakcyjności niszy. Wyższy = lepsza okazja. Formuła: `(Med.Sprzedaż × Med.Cena × 1000) / ((Spons.+1) × log10(Wolumen+2) × (Max.Recenzje+1))` |
| **GMV (PLN)** | Szacunkowy przychód całej niszy (suma Cena × Sprzedaż każdego produktu) |
| **Med. Cena** | Środkowa cena produktów — bardziej wiarygodna niż średnia |
| **Med. Sprzedaż** | Środkowa miesięczna sprzedaż produktów w niszy |
| **Wolumen** | Liczba wszystkich ofert na Allegro (podaż/konkurencja, nie popularność wyszukiwania) |
| **Gwiazda** | Indeks Wschodzących Gwiazd: mediana(Sprzedaż / (Recenzje+1)). Wysoki = szybka sprzedaż bez wielu opinii |
| **Monopol?** | ⚠️ Tak = jeden produkt posiada >40% GMV niszy |
| **Głębokość** | Sprzedaż_Str1 / (Sprzedaż_Str2+1). Wysoka = popyt tylko na str. 1 |
| **Spons. P1** | Liczba sponsorowanych ofert na Str. 1 |
| **Promowane%** | % promowanych ofert na Str. 1 (>70% = rynek "high cost") |
| **Tanie/Średnie/Premium%** | Udział GMV w każdym segmencie cenowym |
""")

        # ── Tabela ─────────────────────────────────────────────────────────────
        display_cols = {
            "Keyword": "Słowo Kluczowe",
            "Smart_Score": "Smart Score",
            "Niche_Score": "Score (Basic)",
            "Smart_D": "D (Popyt)",
            "Smart_C": "C (Konkurencja)",
            "Smart_E": "E (Beton)",
            "Smart_P": "P (Reklamy)",
            "Smart_M": "M (Cena)",
            "Total_GMV": "GMV (PLN)",
            "Median_Price": "Med. Cena",
            "Median_Sales": "Med. Sprzedaż",
            "Volume": "Wolumen",
            "Median_Emerging_Star": "Gwiazda",
            "Is_Monopolized": "Monopol?",
            "Page_Depth_Ratio": "Głębokość",
            "Sponsored_Page_1": "Spons. P1",
            "Promoted_Pct_Page1": "Promowane%",
            "High_Hidden_Cost": "Wys. Koszt?",
            "Active_Listing_Pct": "Aktywne%",
            "Cheap_GMV_Share": "Tanie%",
            "Mid_GMV_Share": "Średnie%",
            "Premium_GMV_Share": "Premium%",
        }
        # Only include columns that exist (guards against old cached data)
        available_cols = {k: v for k, v in display_cols.items() if k in filtered.columns}
        table = filtered[list(available_cols.keys())].rename(columns=available_cols)

        for pct_col in ("Promowane%", "Aktywne%", "Tanie%", "Średnie%", "Premium%"):
            if pct_col in table.columns:
                table[pct_col] = (table[pct_col] * 100).round(1).astype(str) + "%"

        table["GMV (PLN)"] = table["GMV (PLN)"].apply(lambda x: f"PLN {x:,.0f}")
        table["Score (Basic)"] = table["Score (Basic)"].round(2)
        if "Smart Score" in table.columns:
            table["Smart Score"] = table["Smart Score"].round(1)
        table["Med. Cena"] = table["Med. Cena"].apply(lambda x: f"{x:.2f}")
        table["Monopol?"] = table["Monopol?"].map({True: "⚠️ Tak", False: "✅ Nie"})
        table["Wys. Koszt?"] = table["Wys. Koszt?"].map({True: "🔴 Tak", False: "🟢 Nie"})

        sel_event = st.dataframe(
            table,
            use_container_width=True,
            height=560,
            column_config={
                "Słowo Kluczowe": st.column_config.TextColumn(help="Słowo kluczowe z Allegro"),
                "Smart Score": st.column_config.NumberColumn(help=HELP["smart_score"]),
                "Score (Basic)": st.column_config.NumberColumn(
                    help=HELP["niche_score"], format="%.2f"
                ),
                "D (Popyt)": st.column_config.ProgressColumn(
                    help=HELP["smart_d"], format="%.2f", min_value=0.0, max_value=1.0
                ),
                "C (Konkurencja)": st.column_config.ProgressColumn(
                    help=HELP["smart_c"], format="%.2f", min_value=0.0, max_value=1.0
                ),
                "E (Beton)": st.column_config.ProgressColumn(
                    help=HELP["smart_e"], format="%.2f", min_value=0.0, max_value=1.0
                ),
                "P (Reklamy)": st.column_config.ProgressColumn(
                    help=HELP["smart_p"], format="%.2f", min_value=0.0, max_value=1.0
                ),
                "M (Cena)": st.column_config.ProgressColumn(
                    help=HELP["smart_m"], format="%.2f", min_value=0.0, max_value=1.0
                ),
                "GMV (PLN)": st.column_config.TextColumn(help=HELP["total_gmv"]),
                "Med. Cena": st.column_config.TextColumn(help=HELP["median_price"]),
                "Med. Sprzedaż": st.column_config.NumberColumn(help=HELP["median_sales"]),
                "Wolumen": st.column_config.NumberColumn(help=HELP["volume"]),
                "Gwiazda": st.column_config.NumberColumn(help=HELP["emerging_star"], format="%.3f"),
                "Monopol?": st.column_config.TextColumn(help=HELP["monopoly"]),
                "Głębokość": st.column_config.NumberColumn(help=HELP["page_depth"]),
                "Spons. P1": st.column_config.NumberColumn(help=HELP["sponsored_p1"]),
                "Promowane%": st.column_config.TextColumn(help=HELP["hidden_costs"]),
                "Wys. Koszt?": st.column_config.TextColumn(help=HELP["high_hidden_costs"]),
                "Aktywne%": st.column_config.TextColumn(help=HELP["active_listing_pct"]),
                "Tanie%": st.column_config.TextColumn(help=HELP["price_tiers"]),
                "Średnie%": st.column_config.TextColumn(help=HELP["price_tiers"]),
                "Premium%": st.column_config.TextColumn(help=HELP["price_tiers"]),
            },
            on_select="rerun",
            selection_mode="single-row",
        )

        # Feature 1 — row click quick-pick
        _sel_rows = sel_event.selection.rows if sel_event.selection.rows else []
        if _sel_rows:
            _clicked_kw = filtered.iloc[_sel_rows[0]]["Keyword"]
            st.session_state["selected_kw"] = _clicked_kw
            st.info(
                f"✅ Wybrano niszę **{_clicked_kw}** — "
                f"przejdź do zakładki **🔬 Widok Mikro**, aby zobaczyć szczegółową analizę."
            )

        # ── Wykres rozkładu ────────────────────────────────────────────────────
        if len(filtered) > 0:
            st.markdown(
                '<div class="section-header">📈 Rozkład Wyników — Top 30 Nisz</div>'
                '<div class="section-desc">Im wyższy słupek, tym atrakcyjniejsza nisza według wzoru Wynik Niszy.</div>',
                unsafe_allow_html=True,
            )
            fig_dist = px.bar(
                filtered.head(30),
                x="Keyword",
                y="Niche_Score",
                color="Niche_Score",
                color_continuous_scale="Plasma",
                title="Top 30 Nisz według Wyniku",
                labels={"Niche_Score": "Wynik Niszy", "Keyword": ""},
            )
            fig_dist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,15,30,0.8)",
                font_color="#e0e0f0",
                xaxis_tickangle=-40,
                coloraxis_showscale=False,
                margin=dict(t=40, b=120),
                height=380,
            )
            fig_dist.update_traces(marker_line_color="rgba(0,0,0,0)")
            st.plotly_chart(fig_dist, use_container_width=True)

            # Feature 2 — Scatter plot: GMV vs Niche Score
            st.markdown(
                '<div class="section-header">🎯 Mapa Okazji — GMV vs Wynik Niszy</div>'
                '<div class="section-desc">'
                'Najlepsze nisze są w prawym górnym rogu (wysoki wynik + duży rynek). '
                'Wielkość bąbelka = mediana sprzedaży. '
                'Kliknij bąbelek, aby zobaczyć nazwę niszy.'
                '</div>',
                unsafe_allow_html=True,
            )
            _scatter_df = filtered.head(100).copy()
            _scatter_df["Monopol"] = _scatter_df["Is_Monopolized"].map(
                {True: "⚠️ Monopol", False: "✅ Konkurencyjna"}
            )
            fig_scatter = px.scatter(
                _scatter_df,
                x="Niche_Score",
                y="Total_GMV",
                size=_scatter_df["Median_Sales"].clip(lower=1),
                color="Monopol",
                color_discrete_map={"✅ Konkurencyjna": "#6bffb8", "⚠️ Monopol": "#ff6b6b"},
                hover_name="Keyword",
                hover_data={
                    "Niche_Score": ":.2f",
                    "Total_GMV": ":,.0f",
                    "Median_Price": ":.2f",
                    "Median_Sales": True,
                    "Monopol": False,
                },
                labels={
                    "Niche_Score": "Wynik Niszy",
                    "Total_GMV": "GMV (PLN)",
                    "Median_Sales": "Med. Sprzedaż",
                },
                size_max=55,
                title="Mapa Okazji: GMV vs Wynik Niszy (Top 100)",
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,15,30,0.8)",
                font_color="#e0e0f0",
                margin=dict(t=50, b=40, l=10, r=10),
                height=460,
                legend=dict(title="Status:", orientation="h", y=1.08),
                xaxis=dict(showgrid=True, gridcolor="#2d2d4e", title="Wynik Niszy →"),
                yaxis=dict(showgrid=True, gridcolor="#2d2d4e", title="GMV (PLN) →"),
            )
            fig_scatter.update_traces(marker_line_color="rgba(0,0,0,0)", marker_line_width=0)
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.caption(
                "💡 Wskazówka: Szukaj nisz w prawym górnym rogu — duży wynik to mała konkurencja, "
                "a duży GMV to realny rynek. Zielone bąbelki = brak monopolisty."
            )


# ═══════════════════════════════════════════════════════════════════════════════
# ZAKŁADKA 2 — ANALIZA SZCZEGÓŁOWA
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        "<h1 style='color:#e0e0ff; font-size:1.8rem; margin-bottom:0.2rem;'>"
        "🔬 Analiza Szczegółowa</h1>"
        "<p style='color:#8080a0; margin-top:0; font-size:0.9rem;'>"
        "Wybierz słowo kluczowe, aby zobaczyć szczegółową analizę niszy</p>",
        unsafe_allow_html=True,
    )

    all_keywords = sorted(df_clean["Keyword"].unique().tolist())
    if not all_keywords:
        st.error("⚠️ Brak słów kluczowych w danych.")
        st.stop()

    # Feature 1 — pre-select keyword from row click
    _pre_kw = st.session_state.get("selected_kw")
    _pre_idx = all_keywords.index(_pre_kw) if _pre_kw in all_keywords else 0
    selected_kw = st.selectbox(
        "🗂️ Wybierz Słowo Kluczowe / Niszę",
        options=all_keywords,
        index=_pre_idx,
        help="Wybierz słowo kluczowe, aby zobaczyć szczegółową analizę tej niszy rynkowej. "
             "Kliknij wiersz w tabeli Rankingu (zakładka Makro), aby auto-wybrać niszę.",
    )
    # Update session state to reflect user's manual selection too
    st.session_state["selected_kw"] = selected_kw

    kw_df = df_clean[df_clean["Keyword"] == selected_kw].copy()

    if kw_df.empty:
        st.warning(f"Brak danych dla **{selected_kw}**.")
        st.stop()

    kw_df = add_product_gmv(kw_df)

    niche_row = niche_df[niche_df["Keyword"] == selected_kw]
    if niche_row.empty:
        st.warning("Brak obliczonych metryk dla tego słowa kluczowego.")
        st.stop()
    nrow = niche_row.iloc[0]

    # ── Karty KPI ─────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="section-header">📌 Kluczowe Wskaźniki (KPI)</div>'
        '<div class="section-desc">Najważniejsze metryki niszy w pigułce. '
        'Najedź myszką na etykietę każdej karty, aby zobaczyć wyjaśnienie.</div>',
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label" title="{HELP["total_gmv"].replace(chr(10), " ").replace(chr(34), chr(39))}">'
            f'💰 Łączny GMV Niszy</div>'
            f'<div class="kpi-value">PLN {nrow["Total_GMV"]:,.0f}</div>'
            f'<div class="kpi-sub">szac. wartość rynku</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        star_cls = "kpi-good" if nrow["Median_Emerging_Star"] > 5 else ""
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label" title="{HELP["emerging_star"].replace(chr(10), " ").replace(chr(34), chr(39))}">'
            f'⭐ Indeks Wschodzących Gwiazd</div>'
            f'<div class="kpi-value {star_cls}">{nrow["Median_Emerging_Star"]:.2f}</div>'
            f'<div class="kpi-sub">mediana Sprzedaż/(Recenzje+1)</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        mono_cls = "kpi-warn" if nrow["Is_Monopolized"] else "kpi-good"
        mono_label = "⚠️ ZMONOPOLIZOWANA" if nrow["Is_Monopolized"] else "✅ Konkurencyjna"
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label" title="{HELP["monopoly"].replace(chr(10), " ").replace(chr(34), chr(39))}">'
            f'🏛️ Status Monopolu</div>'
            f'<div class="kpi-value" style="font-size:1.1rem;">'
            f'<span class="{mono_cls}">{mono_label}</span></div>'
            f'<div class="kpi-sub">top URL: {nrow["Top_URL_GMV_Share"]*100:.1f}% GMV niszy</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        depth_cls = "kpi-good" if nrow["Page_Depth_Ratio"] < 5 else "kpi-warn"
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label" title="{HELP["page_depth"].replace(chr(10), " ").replace(chr(34), chr(39))}">'
            f'📄 Głębokość Popytu</div>'
            f'<div class="kpi-value {depth_cls}">{nrow["Page_Depth_Ratio"]:.1f}×</div>'
            f'<div class="kpi-sub">Sprzedaż Str.1 / (Sprzedaż Str.2+1)</div></div>',
            unsafe_allow_html=True,
        )

    # Feature 3 — Active Listing % KPI card & Smart Score KPI card
    k5, k6, _, _ = st.columns(4)
    with k5:
        if "Smart_Score" in nrow.index:
            _smart_val = nrow["Smart_Score"]
            _smart_cls = "kpi-good" if _smart_val >= 70 else ("kpi-warn" if _smart_val < 30 else "")
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label" title="{HELP["smart_score"].replace(chr(10), " ").replace(chr(34), chr(39))}">'
                f'🧠 Smart Score (JungleScout)</div>'
                f'<div class="kpi-value {_smart_cls}">{_smart_val:.1f} / 100</div>'
                f'<div class="kpi-sub">Mieszanka 5 czynników biznesowych</div></div>',
                unsafe_allow_html=True,
            )

    with k6:
        if "Active_Listing_Pct" in nrow.index:
            _al_pct = nrow["Active_Listing_Pct"] * 100
            _al_cls = "kpi-good" if _al_pct >= 50 else "kpi-warn"
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label" title="{HELP["active_listing_pct"].replace(chr(10), " ").replace(chr(34), chr(39))}">'
                f'📦 Aktywna Sprzedaż Str.1</div>'
                f'<div class="kpi-value {_al_cls}">{_al_pct:.0f}%</div>'
                f'<div class="kpi-sub">ofert ze ≥1 sprzedażą / str.1</div></div>',
                unsafe_allow_html=True,
            )

    # ── Wyjaśnienia KPI ────────────────────────────────────────────────────────
    with st.expander("ℹ️ Jak interpretować te wskaźniki? (kliknij aby rozwinąć)"):
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown(f"""
**💰 Łączny GMV Niszy**
Szacunkowy całkowity przychód rynku.
*Formuła:* Σ (Cena × Sprzedaż)
→ Duży GMV = duży rynek do zdobycia.

**⭐ Indeks Wschodzących Gwiazd**
Czy nowa oferta może tu zarabiać bez setek opinii?
*Formuła:* mediana(Sprzedaż / (Recenzje+1))
→ Wysoki wynik = tak!
""")
        with col_e2:
            st.markdown(f"""
**🏛️ Status Monopolu**
Czy jeden produkt dominuje cały rynek?
*Próg:* jeden URL > 40% GMV niszy
→ ⚠️ Zmonopolizowana = trudne wejście

**📄 Głębokość Popytu**
Czy klienci kupują tylko z 1. strony wyników?
*Formuła:* Sprzedaż_Str1 / (Sprzedaż_Str2+1)
→ Niska wartość = dostępny popyt na dalszych stronach
""")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Segmenty cenowe + Ukryte Koszty ──────────────────────────────────────
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown(
            '<div class="section-header">💎 Luka Premium — Rozkład GMV wg Segmentów Cenowych</div>'
            '<div class="section-desc">'
            'Produkty podzielone na 3 segmenty (33. i 66. percentyl ceny). '
            'Mały udział Premium = okazja do wejścia z lepszym, droższym produktem.'
            '</div>',
            unsafe_allow_html=True,
        )
        kw_tiered, tier_share = get_price_tiers(kw_df)
        tier_data = {
            "Segment": ["Tanie", "Średnie", "Premium"],
            "Udział GMV %": [
                round(tier_share["Cheap"] * 100, 1),
                round(tier_share["Mid"] * 100, 1),
                round(tier_share["Premium"] * 100, 1),
            ],
        }
        tier_colors = {"Tanie": "#3d85c8", "Średnie": "#6aa84f", "Premium": "#e6b800"}
        fig_tier = px.bar(
            tier_data,
            x="Segment",
            y="Udział GMV %",
            color="Segment",
            color_discrete_map=tier_colors,
            text="Udział GMV %",
            title=f"Udział GMV wg Segmentu Cenowego — {selected_kw}",
        )
        fig_tier.update_traces(
            texttemplate="%{text:.1f}%", textposition="outside", marker_line_width=0
        )
        fig_tier.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,15,30,0.8)",
            font_color="#e0e0f0",
            showlegend=False,
            margin=dict(t=50, b=30, l=10, r=10),
            height=320,
            yaxis=dict(showgrid=True, gridcolor="#2d2d4e", range=[0, 105]),
            xaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_tier, use_container_width=True)
        st.caption(
            "💡 Wskazówka: Jeśli segment Premium ma mały udział GMV, "
            "możesz wejść na rynek z produktem wyższej jakości przy mniejszej konkurencji cenowej."
        )

    with col_right:
        st.markdown(
            '<div class="section-header">🏷️ Ukryte Koszty — Typy Ofert na Str. 1</div>'
            '<div class="section-desc">'
            'Im więcej promowanych/sponsorowanych ofert na str. 1, tym droższy rynek.'
            '</div>',
            unsafe_allow_html=True,
        )
        listing_types = get_page1_listing_types(kw_df)
        pie_labels_pl = {"Organic": "Organiczne", "Promoted": "Promowane", "Sponsored": "Sponsorowane"}
        pie_labels = [pie_labels_pl.get(k, k) for k in listing_types.keys()]
        pie_values = list(listing_types.values())
        pie_colors = ["#4caf50", "#ff9800", "#e94560"]

        if sum(pie_values) == 0:
            st.info("Brak danych ofert na Str. 1.")
        else:
            hidden_tag = "🔴 WYSOKI KOSZT" if nrow["High_Hidden_Cost"] else "🟢 Normalny"
            fig_pie = go.Figure(
                go.Pie(
                    labels=pie_labels,
                    values=pie_values,
                    hole=0.45,
                    marker=dict(colors=pie_colors, line=dict(color="#0f0f1a", width=2)),
                    textinfo="label+percent",
                    textfont=dict(size=13),
                )
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e0e0f0",
                showlegend=True,
                legend=dict(orientation="h", y=-0.15),
                margin=dict(t=40, b=50, l=10, r=10),
                height=320,
                title=dict(
                    text=f"Promowane Str.1: {nrow['Promoted_Pct_Page1']*100:.0f}% — {hidden_tag}",
                    font=dict(size=12),
                ),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        st.caption(
            "💡 Wskazówka: >70% promowanych = musisz płacić za reklamy, by zaistnieć na str. 1. "
            "Szukaj nisz z dużym udziałem ofert organicznych."
        )

    # ── N-Gram ─────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="section-header">🔤 Goldmine Słów Kluczowych — Najczęstsze Słowa Bestsellerów</div>'
        '<div class="section-desc">'
        'Analiza tytułów 20% najlepiej sprzedających się produktów. '
        'Te słowa pojawiają się najczęściej — użyj ich w tytule swojej oferty!'
        '</div>',
        unsafe_allow_html=True,
    )
    ngrams = get_ngram_insights(kw_df)

    if ngrams.empty:
        st.info("Niewystarczająca ilość danych tytułów do analizy słów kluczowych.")
    else:
        ngram_df = ngrams.head(15).reset_index()
        ngram_df.columns = ["Słowo", "Częstość"]
        fig_ng = px.bar(
            ngram_df,
            x="Częstość",
            y="Słowo",
            orientation="h",
            color="Częstość",
            color_continuous_scale="Turbo",
            text="Częstość",
            title="Najczęstsze Słowa w Tytułach Top 20% Produktów",
        )
        fig_ng.update_traces(textposition="outside", marker_line_width=0)
        fig_ng.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,15,30,0.8)",
            font_color="#e0e0f0",
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed", showgrid=False),
            xaxis=dict(showgrid=True, gridcolor="#2d2d4e"),
            margin=dict(t=50, b=20, l=10, r=80),
            height=420,
            showlegend=False,
        )
        st.plotly_chart(fig_ng, use_container_width=True)
        st.caption(
            "💡 Wskazówka: Słowa z tego wykresu to 'złoto' SEO na Allegro. "
            "Zastanów się, które z nich możesz naturalnie wpleść w swój tytuł i opis oferty."
        )

    # ── Top 10 Produktów ──────────────────────────────────────────────────────
    st.markdown(
        '<div class="section-header">🏅 Top 10 Produktów według Sprzedaży</div>'
        '<div class="section-desc">'
        'Najlepiej sprzedające się produkty w tej niszy — Twoja bezpośrednia konkurencja.'
        '</div>',
        unsafe_allow_html=True,
    )
    top_prods = get_top_products(kw_df, n=10)

    if top_prods.empty:
        st.info("Brak danych produktów.")
    else:
        display_top = top_prods.copy()
        if "Price" in display_top.columns:
            display_top["Price"] = display_top["Price"].apply(
                lambda x: f"PLN {x:.2f}" if pd.notna(x) else "—"
            )
        if "Product_GMV" in display_top.columns:
            display_top["Product_GMV"] = display_top["Product_GMV"].apply(
                lambda x: f"PLN {x:,.0f}" if pd.notna(x) else "—"
            )
        if "Emerging_Star_Score" in display_top.columns:
            display_top["Emerging_Star_Score"] = display_top["Emerging_Star_Score"].round(2)
        if "Rating" in display_top.columns:
            display_top["Rating"] = display_top["Rating"].round(2)

        if "Canonical_URL" in display_top.columns:
            display_top["Link"] = display_top["Canonical_URL"]
            display_top = display_top.drop(columns=["Canonical_URL"])

        rename_top = {
            "Title": "Tytuł Produktu",
            "Price": "Cena",
            "Sales": "Sprzedaż",
            "Product_GMV": "GMV",
            "Emerging_Star_Score": "Indeks Gwiazdy",
            "Rating": "⭐ Ocena",
            "Rating_Count": "Recenzje",
            "Sponsored": "Spons.",
            "Promoted": "Promo.",
            "Link": "Link",
        }
        display_top = display_top.rename(
            columns={k: v for k, v in rename_top.items() if k in display_top.columns}
        )

        st.dataframe(
            display_top,
            use_container_width=True,
            height=420,
            column_config={
                "Tytuł Produktu": st.column_config.TextColumn(help="Tytuł oferty scraped z Allegro"),
                "Cena": st.column_config.TextColumn(help="Cena sprzedaży produktu"),
                "Sprzedaż": st.column_config.NumberColumn(help="Szacowana miesięczna sprzedaż (z scrapingu)"),
                "GMV": st.column_config.TextColumn(help=HELP["total_gmv"]),
                "Indeks Gwiazdy": st.column_config.NumberColumn(
                    help=HELP["emerging_star"], format="%.2f"
                ),
                "⭐ Ocena": st.column_config.NumberColumn(help="Ocena produktu (0–5)"),
                "Recenzje": st.column_config.NumberColumn(help="Liczba recenzji produktu"),
                "Spons.": st.column_config.CheckboxColumn(help="Czy oferta jest oznaczona jako Sponsorowana?"),
                "Promo.": st.column_config.CheckboxColumn(help="Czy oferta jest Promowana (płatne wyróżnienie)?"),
                "Link": st.column_config.LinkColumn(
                    "Link",
                    display_text="🔗 Otwórz",
                    help="Otwórz ofertę na Allegro"
                ),
            },
        )

    # ── Szczegóły Wzoru Wyniku Niszy ────────────────────────────────────────────
    with st.expander("📐 Szczegóły Wzoru — Wynik Niszy", expanded=False):
        ms = nrow["Median_Sales"]
        mp = nrow["Median_Price"]
        al_pct = nrow.get("Active_Listing_Pct", 0)
        sp1 = nrow["Sponsored_Page_1"]
        vol = nrow["Volume"]
        mr = nrow["Max_Reviews_Top3"]
        import numpy as np  # noqa
        num = (ms * mp * al_pct) * 1000
        den = (sp1 + 1) * np.log10(vol + 2) * (mr + 1)

        st.markdown(
            f"""
**Wzór:**
```
Wynik = ((Med. Sprzedaż × Med. Cena × Aktywne% Str. 1) × 1000)
         ─────────────────────────────────────────────────────────────
         (Sponsorowane_Str1 + 1) × log10(Wolumen + 2) × (Max_Recenzji_Top3 + 1)
```

| Składnik | Opis | Wartość |
|---|---|---|
| Mediana Sprzedaży | Środkowa sprzedaż aktywnych ofert | `{ms:.1f}` |
| Mediana Ceny | Środkowa cena (PLN) na str. 1 | `{mp:.2f}` |
| Aktywne% Str. 1 | % ofert na str. 1 mających jakąś sprzedaż | `{al_pct * 100:.1f}%` |
| **Licznik** | (Med.Sprzedaż × Med.Cena × Aktywne%) × 1000 | **`{num:,.1f}`** |
| Sponsorowane Str.1 | Liczba sponsorowanych ofert na str. 1 | `{sp1}` |
| Wolumen | Całkowita liczba ofert na Allegro | `{vol:,}` |
| log10(Wolumen + 2) | Logarytm wolumenu (kara za dużą konkurencję) | `{np.log10(vol+2):.4f}` |
| Max Recenzji (Top 3) | Maks. recenzji wśród 3 najlepszych produktów | `{mr}` |
| **Mianownik** | (Spons.+1) × log10(Vol+2) × (MaxRec+1) | **`{den:,.4f}`** |
| 🏆 **Wynik Niszy** | Licznik ÷ Mianownik | **`{nrow['Niche_Score']:.2f}`** |

> **Interpretacja:** Wynik rośnie gdy niszą jest wysoka sprzedaż i ceny, 
> a spada gdy rynek jest nasycony reklamami, ma dużo ofert i produkty ze świetnymi opiniami.
> **Niska konkurencja + wysoki popyt = wysoki wynik = lepsza okazja biznesowa.**
""",
        )
