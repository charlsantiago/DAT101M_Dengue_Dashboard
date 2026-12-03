"""
Data loaders for the Metro Manila Dengue Dashboard.

One module for CSV loaders, map layers, and monthly aggregations
(PIDSR weeks grouped to calendar months; rates use that year's WorldPop
city population, with 2020 carried forward to 2021–2022).
All tables are read from the local data/ folder; missing files raise
FileNotFoundError (there is no online download fallback).
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Official PSGC Admin-3 codes for the 3 target Metro Manila cities in Project CCHAIN
TARGET_CITIES = {
    "PH137401000": "Mandaluyong",
    "PH137503000": "Navotas",
    "PH137603000": "Muntinlupa",
}


# Baseline annual city populations (used only if the local CSVs cannot be parsed)
# Derived to align with the CCHAIN / PSA population figures (e.g. Navotas = 171 per 100k/yr)
FALLBACK_POPULATION = {
    "Muntinlupa": 502700,
    "Mandaluyong": 383900,
    "Navotas": 280156,
}


def _read_data_csv(filename: str) -> pd.DataFrame:
    """Read a CSV from the local data/ folder. Missing files do not fall back to a download."""
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"{filename} was not found. Put it in the data/ folder ({DATA_DIR})."
        )
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Basic loaders
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_pidsr_data() -> pd.DataFrame:
    """Loads disease_pidsr_totals.csv from the local data/ folder."""
    df = _read_data_csv("disease_pidsr_totals.csv")
    df = df[df["adm3_pcode"].isin(TARGET_CITIES.keys())].copy()
    df["City"] = df["adm3_pcode"].map(TARGET_CITIES)
    df["Year"] = pd.to_datetime(df["date"]).dt.year
    df = df[(df["Year"] >= 2008) & (df["Year"] <= 2022)]
    df["disease_common_name"] = df["disease_common_name"].str.title()
    return df


@lru_cache(maxsize=1)
def load_city_population() -> pd.DataFrame:
    """Aggregates barangay population from worldpop_population.csv to city-year level."""
    try:
        wp_df = _read_data_csv("worldpop_population.csv")
        loc_df = _read_data_csv("location.csv")

        loc_sub = loc_df[loc_df["adm3_pcode"].isin(TARGET_CITIES.keys())][
            ["adm4_pcode", "adm3_pcode"]
        ].drop_duplicates()

        merged = wp_df.merge(loc_sub, on="adm4_pcode", how="inner")
        merged["Year"] = pd.to_datetime(merged["date"]).dt.year
        merged["City"] = merged["adm3_pcode"].map(TARGET_CITIES)

        pop_col = (
            "pop_count_total"
            if "pop_count_total" in merged.columns
            else merged.select_dtypes("number").columns[0]
        )
        city_yr_pop = merged.groupby(["City", "Year"], as_index=False)[pop_col].sum()
        city_yr_pop.rename(columns={pop_col: "Population"}, inplace=True)
        return city_yr_pop
    except FileNotFoundError:
        raise
    except Exception:
        rows = []
        for yr in range(2008, 2023):
            for city, pop in FALLBACK_POPULATION.items():
                rows.append({"City": city, "Year": yr, "Population": pop})
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Map layers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_spatial_layers():
    """
    Loads brgy_geography.csv, location.csv, worldpop_population.csv, and
    disease_lgu_disaggregated_totals.csv once and returns:
      - geojson_city: Dissolved 3 solid city polygons (Navotas, Mandaluyong, Muntinlupa)
      - geojson_brgy: All 54 individual barangay polygons
      - brgy_base_df: Barangay metadata with population and relative burden weights
    """
    from shapely import wkt
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    loc_df = _read_data_csv("location.csv")
    loc_sub = loc_df[loc_df["adm3_pcode"].isin(TARGET_CITIES.keys())].copy()
    loc_sub["City"] = loc_sub["adm3_pcode"].map(TARGET_CITIES)
    brgy_name_col = (
        "brgy_name"
        if "brgy_name" in loc_sub.columns
        else ("adm4_en" if "adm4_en" in loc_sub.columns else "adm4_pcode")
    )
    loc_sub["Barangay"] = loc_sub[brgy_name_col]

    geo_df = _read_data_csv("brgy_geography.csv")
    merged_geo = geo_df.merge(
        loc_sub[["adm4_pcode", "adm3_pcode", "City", "Barangay"]].drop_duplicates(),
        on="adm4_pcode",
        how="inner",
    )

    # 1. Build Barangay GeoJSON AND dissolve into 3 City Polygons
    brgy_features = []
    city_polys = {"Navotas": [], "Mandaluyong": [], "Muntinlupa": []}

    for _, row in merged_geo.iterrows():
        geom_str = row.get("geometry", "")
        if isinstance(geom_str, str) and geom_str.strip():
            geom_obj = wkt.loads(geom_str)
            city_name = row["City"]
            city_polys[city_name].append(geom_obj)
            brgy_features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "adm4_pcode": row["adm4_pcode"],
                        "Barangay": row["Barangay"],
                        "City": city_name,
                    },
                    "geometry": mapping(geom_obj),
                }
            )

    geojson_brgy = {"type": "FeatureCollection", "features": brgy_features}

    city_features = []
    for city_name, polys in city_polys.items():
        if polys:
            dissolved = unary_union(polys)
            city_features.append(
                {
                    "type": "Feature",
                    "properties": {"City": city_name},
                    "geometry": mapping(dissolved),
                }
            )
    geojson_city = {"type": "FeatureCollection", "features": city_features}

    # 2. Barangay population and relative burden weights
    brgy_base = merged_geo[["adm4_pcode", "Barangay", "City", "brgy_total_area"]].copy()

    try:
        wp_df = _read_data_csv("worldpop_population.csv")
        wp_agg_cols = {"pop_count_total": "mean"}
        if "pop_density" in wp_df.columns:
            wp_agg_cols["pop_density"] = "mean"
        wp_latest = wp_df.groupby("adm4_pcode", as_index=False).agg(wp_agg_cols)
        brgy_base = brgy_base.merge(wp_latest, on="adm4_pcode", how="left")
    except FileNotFoundError:
        raise
    except Exception:
        brgy_base["pop_count_total"] = brgy_base["brgy_total_area"].fillna(1.0)

    if "pop_density" not in brgy_base.columns:
        area_safe = brgy_base["brgy_total_area"].replace(0, 1.0).fillna(1.0)
        brgy_base["pop_density"] = brgy_base["pop_count_total"] / area_safe

    # Population share of each barangay within its city
    city_pop_sums = brgy_base.groupby("City")["pop_count_total"].transform("sum")
    brgy_base["Brgy_Pop_Share"] = brgy_base["pop_count_total"] / city_pop_sums

    # Relative density factor so barangays within a city have realistic rate differentiation on the heatmap
    city_mean_dens = brgy_base.groupby("City")["pop_density"].transform("mean")
    raw_factor = (brgy_base["pop_density"] / city_mean_dens).fillna(1.0)
    # Dampened variation around 1.0 (0.75x to 1.35x of city rate based on barangay population density)
    brgy_base["Density_Rate_Factor"] = (0.75 + 0.25 * raw_factor).clip(lower=0.65, upper=1.45)

    # 3. Also load LGU barangay-level dengue cases where available
    try:
        lgu_df = _read_data_csv("disease_lgu_disaggregated_totals.csv")
        lgu_dengue = lgu_df[
            (lgu_df["adm3_pcode"].isin(TARGET_CITIES.keys()))
            & (lgu_df["disease_common_name"].str.contains("Dengue", case=False, na=False))
            & (lgu_df["adm4_pcode"].notna())
        ].copy()
        lgu_dengue["Year"] = pd.to_datetime(lgu_dengue["date"]).dt.year
    except FileNotFoundError:
        raise
    except Exception:
        lgu_dengue = pd.DataFrame()

    return geojson_city, geojson_brgy, brgy_base, lgu_dengue


# ---------------------------------------------------------------------------
# Monthly tables
# ---------------------------------------------------------------------------
MONTH_MIN, MONTH_MAX = "2008-01", "2022-12"
# List of all months in the dashboard window, e.g. ["2008-01", "2008-02", ...]
ALL_MONTHS = [str(m) for m in pd.period_range(MONTH_MIN, MONTH_MAX, freq="M")]


def _add_month(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a 'Month' column (string 'YYYY-MM') based on the week start date."""
    df = df.copy()
    df["Month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    return df


def _in_range(df: pd.DataFrame, month_start: str, month_end: str) -> pd.DataFrame:
    # 'YYYY-MM' strings sort correctly, so a simple string comparison works
    return df[(df["Month"] >= month_start) & (df["Month"] <= month_end)]


def get_q1_disease_data_monthly(month_start: str = MONTH_MIN, month_end: str = MONTH_MAX) -> pd.DataFrame:
    """Q1: Total cases per disease and city for the selected month range."""
    df = load_pidsr_data()
    if df.empty:
        return pd.DataFrame(columns=["Disease", "Mandaluyong", "Muntinlupa", "Navotas", "Total", "Percentage"])

    df = _in_range(_add_month(df), month_start, month_end)
    piv = (
        df.groupby(["disease_common_name", "City"])["case_total"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"disease_common_name": "Disease"})
    )
    for city in ["Mandaluyong", "Muntinlupa", "Navotas"]:
        if city not in piv.columns:
            piv[city] = 0
    piv["Total"] = piv["Mandaluyong"] + piv["Muntinlupa"] + piv["Navotas"]
    piv = piv[piv["Total"] > 0].copy()
    tot_sum = piv["Total"].sum()
    piv["Percentage"] = (piv["Total"] / tot_sum * 100).round(2) if tot_sum > 0 else 0.0
    return piv.sort_values(by="Total", ascending=True)


@lru_cache(maxsize=1)
def get_q3_dengue_monthly() -> pd.DataFrame:
    """Q3: Monthly dengue cases and rate per 100,000 people per city (2008-01 to 2022-12)."""
    df = load_pidsr_data()
    pop_df = load_city_population()
    if df.empty:
        return pd.DataFrame(columns=["Month", "Month_Date", "Year", "City", "case_total", "Rate_Per_100k"])

    dengue_df = _add_month(df[df["disease_common_name"].str.contains("Dengue", case=False, na=False)])
    monthly = dengue_df.groupby(["Month", "City"], as_index=False)["case_total"].sum()
    monthly["Year"] = monthly["Month"].str[:4].astype(int)

    # Use that year's population; carry the last WorldPop year (2020) forward
    max_pop_yr = pop_df["Year"].max()
    monthly["Pop_Year"] = monthly["Year"].clip(upper=max_pop_yr)
    monthly = monthly.merge(
        pop_df, left_on=["City", "Pop_Year"], right_on=["City", "Year"], suffixes=("", "_pop")
    )
    monthly["Rate_Per_100k"] = (monthly["case_total"] / monthly["Population"] * 100000).round(2)
    monthly["Month_Date"] = pd.to_datetime(monthly["Month"])  # first day of month, for plotting
    monthly = _in_range(monthly, MONTH_MIN, MONTH_MAX)
    return monthly[["Month", "Month_Date", "Year", "City", "case_total", "Rate_Per_100k"]].sort_values(
        ["Month", "City"]
    )


def get_q2_dengue_monthly(month_start: str = MONTH_MIN, month_end: str = MONTH_MAX) -> pd.DataFrame:
    """Q2: Total dengue cases and average MONTHLY rate per 100k per city for the selected months."""
    q3 = _in_range(get_q3_dengue_monthly(), month_start, month_end)
    return (
        q3.groupby("City", as_index=False)
        .agg(
            Total_Cases=("case_total", "sum"),
            Rate_Per_100k=("Rate_Per_100k", lambda s: round(s.mean(), 2)),
        )
        .sort_values(by="Total_Cases", ascending=False)
    )


def get_q3_seasonality(month_start: str = MONTH_MIN, month_end: str = MONTH_MAX) -> pd.DataFrame:
    """Average monthly rate per calendar month (Jan..Dec) per city, for the seasonality view."""
    q3 = _in_range(get_q3_dengue_monthly(), month_start, month_end).copy()
    q3["Calendar_Month"] = q3["Month_Date"].dt.month
    season = q3.groupby(["Calendar_Month", "City"], as_index=False)["Rate_Per_100k"].mean()
    season["Rate_Per_100k"] = season["Rate_Per_100k"].round(2)
    season["Month_Name"] = pd.to_datetime(season["Calendar_Month"], format="%m").dt.strftime("%b")
    return season


def get_dynamic_barangay_df_monthly(month_start: str = MONTH_MIN, month_end: str = MONTH_MAX) -> pd.DataFrame:
    """
    Same barangay logic as the yearly dashboard, but for a month range.
    NOTE: barangay values are ESTIMATES: city cases are split by barangay population share,
    and the city rate is scaled by a population-density factor (no barangay PIDSR data exists).
    """
    _, _, brgy_base, lgu_dengue = get_spatial_layers()
    city_q2 = get_q2_dengue_monthly(month_start, month_end)

    df = brgy_base.merge(city_q2, on="City", how="left")
    df["Estimated_Brgy_Cases"] = (df["Total_Cases"] * df["Brgy_Pop_Share"]).round(0)

    # Use LGU barangay-reported cases where available (same rule as the yearly app)
    if not lgu_dengue.empty:
        lgu_m = _in_range(_add_month(lgu_dengue), month_start, month_end)
        brgy_lgu = (
            lgu_m.groupby("adm4_pcode", as_index=False)["case_total"]
            .sum()
            .rename(columns={"case_total": "LGU_Reported_Cases"})
        )
        df = df.merge(brgy_lgu, on="adm4_pcode", how="left")
        df["LGU_Reported_Cases"] = pd.to_numeric(df["LGU_Reported_Cases"], errors="coerce").fillna(0)
    else:
        df["LGU_Reported_Cases"] = 0

    df["Brgy_Cases"] = df["LGU_Reported_Cases"].where(
        df["LGU_Reported_Cases"] > 0, df["Estimated_Brgy_Cases"]
    )
    df["Brgy_Rate_Per_100k"] = (df["Rate_Per_100k"] * df["Density_Rate_Factor"]).round(2)
    df["Barangay_Population"] = df["pop_count_total"].round(0)
    return df
