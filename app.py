"""
Metro Manila Dengue Dashboard: MONTHLY version (runs on port 8051).
Same layout, filters, KPIs and Q1-Q3 charts as app.py, but everything is by month.
The time range is chosen with a Databricks-style picker (quick ranges + custom months).
Play button: animates the charts month by month through the applied range.
FAQ button (header): a plain Frequently Asked Questions page (data/faq/dashboard_faq.json).
Run:  python app.py
      then open http://127.0.0.1:8051   (change with --port)
"""
import argparse
import os
import re
import sys
from pathlib import Path

# So `from src...` works when the app is launched or imported from another cwd.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

OPTIONS = ("core", "all")


def _parse_cli():
    """--option core|all (default: core, or the DASH_OPTION env var) and --port.
    Uses parse_known_args so `import app` (tests, gunicorn) never breaks on other argv."""
    parser = argparse.ArgumentParser(description="Metro Manila Dengue Dashboard",
                                     add_help=(__name__ == "__main__"))
    parser.add_argument("--option", choices=OPTIONS, default=None,
                        help="core = Views 1-3 (default); all = also show View 4 Plan & act")
    parser.add_argument("--port", type=int, default=int(os.environ.get("DASH_PORT", 8051)))
    try:
        args, _ = parser.parse_known_args(sys.argv[1:] if __name__ == "__main__" else [])
    except SystemExit:
        if __name__ == "__main__":
            raise
        args = parser.parse_args([])
    opt = (args.option or os.environ.get("DASH_OPTION", "core")).strip().lower()
    if opt not in OPTIONS:
        opt = "core"
    os.environ["DASH_OPTION"] = opt   # so DASH_OPTION=all still works without --option
    return opt, args.port


OPTION, PORT = _parse_cli()
INCLUDE_PLAN = OPTION == "all"

from dash import Dash, html, dcc, Input, Output, State, callback, ctx, ALL, no_update
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shapely.geometry import shape

from src.palette import (
    AXIS,
    CITY_COLORS,
    CITY_ORDER,
    DENGUE as DENGUE_C,
    DENGUE_DARK,
    DENGUE_LIGHT,
    DENGUE_SOFT,
    DENGUE_SOFT_FILL,
    DLSU_GREEN,
    FLOOD_HIGH,
    FLOOD_MED,
    GREEN,
    GRID,
    HUMIDITY,
    INK,
    MUTED,
    RAIN,
    RAIN_DARK,
    RAIN_LIGHT,
    RANK_DOWN,
    RANK_FLAT,
    RANK_UP,
    SCALE_CARD,
    SCALE_DENGUE,
    SCALE_RAIN,
    SCALE_SPI,
    TEMP,
    WATERMARK,
    WET_DRY,
)
from src.data_loader import (
    ALL_MONTHS,
    MONTH_MIN,
    MONTH_MAX,
    get_spatial_layers,
    load_pidsr_data,
    load_city_population,
    get_q1_disease_data_monthly,
    get_q2_dengue_monthly,
    get_q3_dengue_monthly,
    get_q3_seasonality,
    get_dynamic_barangay_df_monthly,
    _add_month,
)
from src.faq_loader import load_faq

# ---------------------------------------------------------------------------
# Precompute spatial geometry layers & full monthly time-series at startup
# ---------------------------------------------------------------------------
GEOJSON_CITY, GEOJSON_BRGY, BRGY_BASE, _ = get_spatial_layers()
Q3_DF = get_q3_dengue_monthly()

# Filter Modes for "Cities / Barangays" (same as yearly app)
VIEW_ALL_CITIES = "all_cities"
VIEW_ALL_BRGY = "all_brgy"

LOCATION_OPTIONS = [
    {"label": "Show all cities", "value": VIEW_ALL_CITIES},
    {"label": "Show all cities (by barangay)", "value": VIEW_ALL_BRGY},
    {"label": "Navotas (by barangay)", "value": "Navotas"},
    {"label": "Mandaluyong (by barangay)", "value": "Mandaluyong"},
    {"label": "Muntinlupa (by barangay)", "value": "Muntinlupa"},
]

CAMERA_SETTINGS = {
    VIEW_ALL_CITIES: {"lat": 14.535, "lon": 121.00, "zoom": 10.1},
    VIEW_ALL_BRGY: {"lat": 14.535, "lon": 121.00, "zoom": 10.1},
    "Navotas": {"lat": 14.666, "lon": 120.942, "zoom": 12.6},
    "Mandaluyong": {"lat": 14.583, "lon": 121.040, "zoom": 13.0},
    "Muntinlupa": {"lat": 14.408, "lon": 121.035, "zoom": 11.8},
}


OUTBREAK_YEARS = [2010, 2012, 2015, 2019, 2022]

METRIC_RATE = "Rate / 100k"
METRIC_TOTAL = "Total cases"
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS = MONTH_ABBR

TREND_MONTHLY = "monthly"
TREND_SEASON = "season"

# ---------------------------------------------------------------------------
# Databricks-style time range picker
# Quick ranges are relative to the LATEST month in the data (MONTH_MAX = 2022-12)
# ---------------------------------------------------------------------------
def _months_back(n: int) -> str:
    """First month of the last n months ending at MONTH_MAX (e.g. n=12 -> '2022-01')."""
    return str(pd.Period(MONTH_MAX, freq="M") - (n - 1))


QUICK_RANGES = {
    "last6m": ("Last 6 months", _months_back(6), MONTH_MAX),
    "last12m": ("Last 12 months", _months_back(12), MONTH_MAX),
    "last3y": ("Last 3 years", _months_back(36), MONTH_MAX),
    "last5y": ("Last 5 years", _months_back(60), MONTH_MAX),
    "all": ("All time", MONTH_MIN, MONTH_MAX),
}
YEARS = sorted({int(m[:4]) for m in ALL_MONTHS})
YEAR_OPTIONS = [{"label": str(y), "value": y} for y in YEARS]
MONTH_NAME_OPTIONS = [
    {"label": pd.Timestamp(2000, m, 1).strftime("%b"), "value": m} for m in range(1, 13)
]
DEFAULT_RANGE = {"start": MONTH_MIN, "end": MONTH_MAX, "label": "All time"}


def _split(month: str) -> tuple[int, int]:
    """'2019-03' -> (2019, 3)"""
    return int(month[:4]), int(month[5:7])


def _join(year, month) -> str | None:
    """(2019, 3) -> '2019-03'"""
    if year is None or month is None:
        return None
    return f"{int(year)}-{int(month):02d}"


def _to_index(month: str) -> int:
    """'2008-01' -> 0 ... '2022-12' -> 179 (position on the month slider)"""
    return ALL_MONTHS.index(month)


# Slider tick marks: one per year (label only on even years so they don't overlap)
SLIDER_MARKS = {
    _to_index(f"{y}-01"): (str(y) if y % 2 == 0 else "") for y in YEARS
}


def _range_text(time_range: dict) -> str:
    return f"{time_range['start']} → {time_range['end']}"

REFERENCE_LINKS = [
    ("Philippines - Subnational Administrative Boundaries (HDX)", "https://data.humdata.org/dataset/cod-ab-phl"),
    ("CCHAIN (Kaggle)", "https://www.kaggle.com/datasets/thinkdatasci/project-cchain"),
    ("DOH PIDSR", "https://doh.gov.ph/health-statistics/pidsr"),
    ("GADM", "https://gadm.org/"),
    ("Thinking Machines / CCHAIN", "https://thinkingmachines.github.io/project-cchain/"),
]

app = Dash(__name__, title="Metro Manila Dengue Dashboard")
server = app.server


def _focused_city(view_mode: str) -> str | None:
    """Returns the specific city name if a single-city view is selected, else None."""
    if view_mode in ("Navotas", "Mandaluyong", "Muntinlupa"):
        return view_mode
    return None


def _months_from_range(time_range) -> tuple[str, str]:
    """Reads ('YYYY-MM', 'YYYY-MM') from the time-range store."""
    if isinstance(time_range, dict) and time_range.get("start") and time_range.get("end"):
        return time_range["start"], time_range["end"]
    return MONTH_MIN, MONTH_MAX


# ---------------------------------------------------------------------------
# Play animation: speed -> milliseconds between frames (one frame = one month)
# ---------------------------------------------------------------------------
ANIM_SPEEDS = {0.5: 800, 1.0: 400, 2.0: 200, 4.0: 110}


def _range_months(time_range) -> list[str]:
    m0, m1 = _months_from_range(time_range)
    return [m for m in ALL_MONTHS if m0 <= m <= m1]


def _anim_label(frame, time_range, playing) -> str:
    time_range = time_range or DEFAULT_RANGE
    months = _range_months(time_range)
    if frame is None or not months:
        return f"Full range {_range_text(time_range)} · press ▶ Play to animate month by month"
    frame = min(int(frame), len(months) - 1)
    state = "▶ Playing" if playing else "⏸ Paused at"
    return f"{state} {months[frame]}  ({frame + 1}/{len(months)} months, from {months[0]})"


def compute_kpis(view_mode: str, month_start: str, month_end: str) -> dict:
    """Overview KPIs from the month-filtered dengue data."""
    city = _focused_city(view_mode)
    q3 = Q3_DF[(Q3_DF["Month"] >= month_start) & (Q3_DF["Month"] <= month_end)].copy()
    q3_city = q3[q3["City"] == city] if city else q3

    total_cases = int(q3_city["case_total"].sum()) if not q3_city.empty else 0

    if not q3.empty:
        city_rates = q3.groupby("City")["Rate_Per_100k"].mean()
        if city and city in city_rates:
            avg_rate = float(city_rates[city])
            highest_city = city
        else:
            avg_rate = float(city_rates.mean())
            highest_city = str(city_rates.idxmax())
    else:
        avg_rate = 0.0
        highest_city = "—"

    if not q3_city.empty:
        by_month = q3_city.groupby("Month")["Rate_Per_100k"].mean()
        peak_month = str(by_month.idxmax())
    else:
        peak_month = "—"

    return {
        "total_cases": f"{total_cases:,}",
        "avg_rate": f"~{avg_rate:.1f}",
        "highest_city": highest_city,
        "peak_month": peak_month,
    }


# ---------------------------------------------------------------------------
# Q1 bar chart race: monthly cases per disease x city, precomputed once
# ---------------------------------------------------------------------------
Q1_MODE_MONTH = "month"
Q1_MODE_CUMULATIVE = "cumulative"


def _build_q1_cube() -> pd.DataFrame:
    """Index (Month, Disease) -> columns Navotas / Muntinlupa / Mandaluyong (reported cases)."""
    df = load_pidsr_data()
    if df.empty:
        return pd.DataFrame(columns=CITY_ORDER, index=pd.MultiIndex.from_tuples([], names=["Month", "Disease"]))
    df = _add_month(df)
    cube = (
        df.groupby(["Month", "disease_common_name", "City"])["case_total"].sum()
        .unstack(fill_value=0)
    )
    for c in CITY_ORDER:
        if c not in cube.columns:
            cube[c] = 0
    cube.index.names = ["Month", "Disease"]
    return cube[CITY_ORDER].sort_index()


Q1_CUBE = _build_q1_cube()


def _q1_counts(m_from: str, m_to: str, diseases: list[str]) -> pd.DataFrame:
    """Cases per disease (rows, in the given order) and city between two months (inclusive)."""
    months = Q1_CUBE.index.get_level_values("Month")
    part = Q1_CUBE[(months >= m_from) & (months <= m_to)]
    out = part.groupby(level="Disease").sum().reindex(diseases, fill_value=0)
    out["Total"] = out[CITY_ORDER].sum(axis=1)
    return out


def _rank(totals: pd.Series, base_order: list[str]) -> dict:
    """Rank 0 = most cases. Ties keep the full-range order, so equal (e.g. 0) bars don't flicker."""
    base = {d: i for i, d in enumerate(base_order)}
    ordered = sorted(base_order, key=lambda d: (-float(totals.get(d, 0)), base[d]))
    return {d: r for r, d in enumerate(ordered)}


def _prev_month(month: str) -> str | None:
    i = ALL_MONTHS.index(month)
    return ALL_MONTHS[i - 1] if i > 0 else None


def build_q1_figure(
    view_mode: str = VIEW_ALL_CITIES,
    month_start: str = MONTH_MIN,
    month_end: str = MONTH_MAX,
    anim_end: str | None = None,
    transition_ms: int | None = None,
    mode: str = Q1_MODE_MONTH,
) -> go.Figure:
    """
    Q1: Ranked (bar-chart-race style) horizontal stacked bars of cases per disease.
      mode "month"      -> cases in ONE month only (the animated month, or the last month of the range)
      mode "cumulative" -> running total from month_start up to that month
    Bars are re-sorted every month (most cases on top). The y-axis is numeric (rank), so bars glide
    to their new position with the Plotly transition. Arrows show rank change vs the previous month.
    """
    full = _q1_counts(month_start, month_end, sorted(Q1_CUBE.index.get_level_values("Disease").unique()))
    full = full[full["Total"] > 0].sort_values("Total", ascending=False)
    diseases = list(full.index) or ["(no data)"]
    n = len(diseases)
    cur = anim_end or month_end
    prev = _prev_month(cur)

    if mode == Q1_MODE_CUMULATIVE:
        vals = _q1_counts(month_start, cur, diseases)
        prev_vals = _q1_counts(month_start, prev, diseases) if prev and prev >= month_start else None
        x_max = float(full["Total"].max()) if not full.empty else 1.0
    else:
        vals = _q1_counts(cur, cur, diseases)
        prev_vals = _q1_counts(prev, prev, diseases) if prev else None
        # Fixed axis = the biggest single-month value of any disease in the applied range
        months = Q1_CUBE.index.get_level_values("Month")
        rng = Q1_CUBE[(months >= month_start) & (months <= month_end)].sum(axis=1)
        x_max = float(rng.max()) if len(rng) else 1.0
    x_max = max(x_max, 1.0)

    rank = _rank(vals["Total"], diseases)
    ranks = [rank[d] for d in diseases]
    prev_rank = _rank(prev_vals["Total"], diseases) if prev_vals is not None else None

    # "1,234 ▲2" labels (red = moved up = more cases relative to others, green = moved down)
    value_text, value_color = [], []
    for d in diseases:
        tot = int(vals.at[d, "Total"])
        arrow, color = "", RANK_FLAT
        if prev_rank is not None and not (tot == 0 and int(prev_vals.at[d, "Total"]) == 0):
            move = prev_rank[d] - rank[d]
            if move > 0:
                arrow, color = f"  ▲{move}", RANK_UP
            elif move < 0:
                arrow, color = f"  ▼{-move}", RANK_DOWN
        value_text.append(f" {tot:,}{arrow}")
        value_color.append(color)

    fig = go.Figure()
    focus = _focused_city(view_mode)
    for city in CITY_ORDER:
        fig.add_trace(go.Bar(
            x=[int(vals.at[d, city]) for d in diseases],
            y=ranks,
            orientation="h",
            name=city,
            marker=dict(color=CITY_COLORS[city], opacity=(1.0 if (not focus or city == focus) else 0.3)),
            customdata=diseases,
            hovertemplate="<b>%{customdata}</b><br>" + city + ": %{x:,} cases<extra></extra>",
        ))
    # Disease names on the left of each bar (a text trace, so it moves with the bar)
    fig.add_trace(go.Scatter(
        x=[0] * n, y=ranks, text=diseases, mode="text", textposition="middle left",
        textfont=dict(size=11, color=AXIS), cliponaxis=False, hoverinfo="skip", showlegend=False,
    ))
    # Value + rank change at the end of each bar
    fig.add_trace(go.Scatter(
        x=[float(vals.at[d, "Total"]) for d in diseases], y=ranks, text=value_text, mode="text",
        textposition="middle right", textfont=dict(size=11, color=value_color), cliponaxis=False,
        hoverinfo="skip", showlegend=False,
    ))
    # Big month "watermark" in the bottom-right corner (bar chart race style)
    stamp = cur if mode == Q1_MODE_MONTH else f"→ {cur}"
    fig.add_trace(go.Scatter(
        x=[x_max * 1.2], y=[n - 0.6], text=[stamp], mode="text", textposition="top left",
        textfont=dict(size=22, color=WATERMARK), cliponaxis=False, hoverinfo="skip", showlegend=False,
    ))

    if anim_end:  # titles are not redrawn during transitions, so keep them month-free while playing
        title = ("Cases per Disease: this month, ranked" if mode == Q1_MODE_MONTH
                 else f"Cumulative Cases per Disease from {month_start}, ranked")
    else:
        title = (f"Cases per Disease in {cur} (latest month, ranked)" if mode == Q1_MODE_MONTH
                 else f"Total Reported Disease Cases ({month_start} to {month_end}), ranked")

    fig.update_layout(
        title=title,
        barmode="stack",
        height=360,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(title="Number of Reported Cases", range=[0, x_max * 1.22], gridcolor=GRID),
        # Rank 0 at the top; fixed range so the chart never rescales
        yaxis=dict(range=[n - 0.5, -0.5], showticklabels=False, showgrid=False, zeroline=False, title=""),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, title_text="City", traceorder="normal"),
        margin=dict(l=150, r=16, t=48, b=64),
        font=dict(size=12),
        bargap=0.25,
    )
    if transition_ms:
        fig.update_layout(transition=dict(duration=transition_ms, easing="cubic-in-out"))
    return fig


def build_q2_map(metric_choice: str, view_mode: str, month_start: str = MONTH_MIN, month_end: str = MONTH_MAX) -> go.Figure:
    """Q2 Choropleth Map (same 3 view modes as the yearly app) for the selected months."""
    cam = CAMERA_SETTINGS.get(view_mode, CAMERA_SETTINGS[VIEW_ALL_CITIES])
    period = f"{month_start} to {month_end}"

    if view_mode == VIEW_ALL_CITIES:
        city_df = get_q2_dengue_monthly(month_start, month_end)
        color_col = "Rate_Per_100k" if metric_choice == METRIC_RATE else "Total_Cases"
        color_label = "City Avg Monthly<br>Rate / 100k" if metric_choice == METRIC_RATE else "City Total Cases"

        fig = px.choropleth_map(
            city_df,
            geojson=GEOJSON_CITY,
            locations="City",
            featureidkey="properties.City",
            color=color_col,
            color_continuous_scale=SCALE_DENGUE,
            map_style="carto-positron",
            zoom=cam["zoom"],
            center={"lat": cam["lat"], "lon": cam["lon"]},
            opacity=0.84,
            hover_name="City",
            hover_data={"Total_Cases": ":,", "Rate_Per_100k": True, "City": False},
            labels={
                "Total_Cases": f"Total Dengue Cases ({period})",
                "Rate_Per_100k": f"Avg Monthly Rate / 100k ({period})",
            },
        )
        fig.update_traces(marker_line_width=2.0, marker_line_color=AXIS)
    else:
        brgy_df = get_dynamic_barangay_df_monthly(month_start, month_end)
        focus_city = _focused_city(view_mode)
        plot_df = brgy_df[brgy_df["City"] == focus_city].copy() if focus_city else brgy_df.copy()

        if metric_choice == METRIC_RATE:
            color_col = "Brgy_Rate_Per_100k"
            color_label = "Est. Brgy Monthly<br>Rate / 100k"
        else:
            color_col = "Brgy_Cases"
            color_label = "Est. Brgy Cases"

        fig = px.choropleth_map(
            plot_df,
            geojson=GEOJSON_BRGY,
            locations="adm4_pcode",
            featureidkey="properties.adm4_pcode",
            color=color_col,
            color_continuous_scale=SCALE_DENGUE,
            map_style="carto-positron",
            zoom=cam["zoom"],
            center={"lat": cam["lat"], "lon": cam["lon"]},
            opacity=0.84,
            hover_name="Barangay",
            hover_data={
                "City": True,
                "Brgy_Cases": ":,",
                "Brgy_Rate_Per_100k": True,
                "Barangay_Population": ":,",
                "Total_Cases": ":,",
                "Rate_Per_100k": True,
                "adm4_pcode": False,
            },
            labels={
                "Brgy_Cases": f"Estimated Barangay Cases ({period})",
                "Brgy_Rate_Per_100k": f"Estimated Barangay Avg Monthly Rate / 100k ({period})",
                "Barangay_Population": "Avg Barangay Population",
                "Total_Cases": "City Total Cases",
                "Rate_Per_100k": "City Avg Monthly Rate / 100k",
            },
        )
        fig.update_traces(marker_line_width=1.1, marker_line_color="#334155")

    fig.update_layout(
        height=680,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="white",
        coloraxis_colorbar=dict(title=color_label, thickness=12, len=0.55),
    )
    return fig


def _style_focus(fig: go.Figure, view_mode: str) -> None:
    focus = _focused_city(view_mode)
    if focus:
        for tr in fig.data:
            if tr.name == focus:
                tr.update(opacity=1.0, line=dict(width=3))
            else:
                tr.update(opacity=0.22, line=dict(width=1.5))
    else:
        fig.update_traces(line=dict(width=2), opacity=1.0)



# Left-to-right bar order and legend both use CITY_ORDER (Mandaluyong, Muntinlupa, Navotas)
SEASON_BAR_ORDER = CITY_ORDER


def _year_span_label(month_start: str, month_end: str) -> str:
    """Short range for chart titles, e.g. '2008 to 2022' or '2019' or '2019-03 to 2019-11'."""
    y0, y1 = month_start[:4], month_end[:4]
    full_years = month_start[5:] == "01" and month_end[5:] == "12"
    if y0 == y1:
        return y0 if full_years else f"{month_start} to {month_end}"
    return f"{y0} to {y1}" if full_years else f"{month_start} to {month_end}"



def _city_year_shade(hex_color: str, t: float) -> str:
    """Subtle per-year tint of a city colour. t=0 is lighter/desaturated (older years), t=1 is the full colour."""
    import colorsys
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255
    hv, s, v = colorsys.rgb_to_hsv(r, g, b)
    s2 = s * (0.42 + 0.58 * t)
    v2 = min(1.0, v + (1.0 - v) * 0.42 * (1.0 - t))
    rr, gg, bb = colorsys.hsv_to_rgb(hv, s2, v2)
    return f"#{int(round(rr * 255)):02x}{int(round(gg * 255)):02x}{int(round(bb * 255)):02x}"


def _seasonality_city_year_figure(view_mode, month_start, month_end, show_end):
    """Grouped bars (one per city) stacked by year: total cases in each calendar month.

    Uses barmode='relative' and a per-city offsetgroup so the three cities sit side by side,
    while each city's years stack with a thin white line between segments.
    Y-axis is Total Cases (stacking rates would not be meaningful). Follows the city filter
    and the selected year/month range.
    """
    df = Q3_DF[(Q3_DF["Month"] >= month_start) & (Q3_DF["Month"] <= show_end)].copy()
    cities = [c for c in SEASON_BAR_ORDER if c in set(df["City"])]
    if view_mode in CITY_ORDER:
        cities = [c for c in cities if c == view_mode]
    fig = go.Figure()
    if df.empty or not cities:
        fig.update_layout(title="Dengue Seasonality: Cases by Month (no data in this range)")
        return fig
    years = sorted(int(y) for y in df["Year"].unique())
    n_y = max(len(years) - 1, 1)
    y0, y1 = int(str(month_start)[:4]), int(str(month_end)[:4])
    title = f"Dengue Seasonality: Cases by Month ({y0} to {y1})"
    if show_end != month_end:
        title = f"Dengue Seasonality: Cases by Month ({y0} to {int(str(show_end)[:4])}, through {show_end})"
    # Add cities left-to-right as Mandaluyong, Muntinlupa, Navotas (offsetgroup order).
    # showlegend only on each city's last (full-colour) year so the legend swatch is not a pale tint.
    # legendrank keeps the legend in CITY_ORDER without changing bar order.
    last_year = {c: int(df.loc[df["City"] == c, "Year"].max()) for c in cities}
    for city in cities:
        cdf = df[df["City"] == city]
        for i, year in enumerate(years):
            row = cdf[cdf["Year"] == year]
            if row.empty:
                continue
            by_m = {int(m): float(v) for m, v in zip(row["Month_Date"].dt.month, row["case_total"])}
            ys = [by_m.get(m, 0) for m in range(1, 13)]
            if not any(ys):
                continue
            t = i / n_y
            fig.add_bar(
                x=MONTH_ABBR,
                y=ys,
                name=city,
                legendgroup=city,
                legendrank=CITY_ORDER.index(city) + 1,
                showlegend=(year == last_year[city]),
                offsetgroup=city,
                alignmentgroup="season",
                marker=dict(color=_city_year_shade(CITY_COLORS[city], t),
                            line=dict(color="white", width=1)),
                hovertemplate=f"{city}<br>%{{x}} %{{customdata}}<br>Cases: %{{y:,.0f}}<extra></extra>",
                customdata=[year] * 12,
            )
    fig.update_layout(
        barmode="relative",
        title=title,
        xaxis=dict(title="", categoryorder="array", categoryarray=MONTH_ABBR, tickangle=0),
        yaxis=dict(title="Total Cases", rangemode="tozero", gridcolor=GRID, zeroline=False),
        bargap=0.28,
        bargroupgap=0.08,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0, title_text="",
                    traceorder="normal", itemsizing="constant"),
    )
    return fig


def _seasonality_anim_ymax(month_start: str, month_end: str) -> float:
    """Largest value the cumulative seasonality line reaches at ANY frame of the animation
    (expanding mean per city + calendar month), so the y-axis can stay fixed while playing."""
    q3 = Q3_DF[(Q3_DF["Month"] >= month_start) & (Q3_DF["Month"] <= month_end)].copy()
    if q3.empty:
        return 1.0
    q3["Calendar_Month"] = q3["Month_Date"].dt.month
    q3 = q3.sort_values("Month")
    exp_mean = q3.groupby(["City", "Calendar_Month"])["Rate_Per_100k"].expanding().mean()
    return float(exp_mean.max())


def build_q3_figure(
    view_mode: str = VIEW_ALL_CITIES,
    month_start: str = MONTH_MIN,
    month_end: str = MONTH_MAX,
    trend_view: str = TREND_MONTHLY,
    anim_end: str | None = None,
    transition_ms: int | None = None,
    metric: str = METRIC_RATE,
) -> go.Figure:
    """
    Q3: Monthly dengue rate per 100k (time series) OR seasonality (average by calendar month).
    anim_end (Play animation): only data up to anim_end is drawn (the line grows), the axes stay
    fixed to the full range, and a dashed marker shows the current month.
    """
    show_end = anim_end or month_end
    use_rate = (metric or METRIC_RATE) == METRIC_RATE
    ycol = "Rate_Per_100k" if use_rate else "case_total"
    what = "Rate per 100,000" if use_rate else "Cases"
    if trend_view == TREND_SEASON:
        fig = _seasonality_city_year_figure(view_mode, month_start, month_end, show_end)
    else:
        full = Q3_DF[(Q3_DF["Month"] >= month_start) & (Q3_DF["Month"] <= month_end)]
        df = full[full["Month"] <= show_end].copy()
        fig = px.line(
            df,
            x="Month_Date",
            y=ycol,
            color="City",
            color_discrete_map=CITY_COLORS,
            category_orders={"City": CITY_ORDER},
            hover_data={"Month": True, "case_total": ":,", "Month_Date": False},
            labels={"case_total": "Cases", "Month": "Month"},
            title=(f"Monthly Dengue {'Cases per 100,000' if use_rate else 'Cases'} (through {anim_end})" if anim_end
                   else f"Monthly Dengue {'Cases per 100,000' if use_rate else 'Cases'} "
                        f"({_year_span_label(month_start, month_end)})"),
        )
        # Shade the known outbreak years so they are easy to spot
        for yr in OUTBREAK_YEARS:
            x0, x1 = f"{yr}-01", f"{yr}-12"
            if month_start <= x1 and month_end >= x0:
                fig.add_vrect(
                    x0=max(x0, month_start) + "-01",
                    x1=pd.Period(min(x1, month_end)).end_time.strftime("%Y-%m-%d"),
                    fillcolor=DENGUE_SOFT,
                    opacity=0.12,
                    line_width=0,
                    annotation_text=f"{yr}",
                    annotation_position="top left",
                )
        _style_focus(fig, view_mode)
        # Zoomable axis: Plotly picks the ticks itself (no fixed dtick/tickvals), and the label format
        # depends on the zoom level. Zoomed out (ticks a year or more apart) -> just the year ("2008").
        # Zoomed in (ticks 1-11 months apart) -> month names (MMM) with the year underneath.
        # Very deep zoom (ticks less than a month apart) -> "Mon DD".
        xaxis = dict(
            title="Month",
            tickformatstops=[
                # Every stop is two lines with the YEAR ALWAYS ON LINE 2, so year labels sit on the same
                # baseline at every zoom level and the axis area never changes height while zooming.
                dict(dtickrange=[None, 28 * 86400000], value="%b %d<br>%Y"),   # ticks < 1 month apart (ms)
                dict(dtickrange=["M1", "M12"], value="%b<br>%Y"),   # month level: Jan / 2019, Feb / 2019 ...
                dict(dtickrange=["M12", None], value="\u00a0<br>%Y"),   # year level: blank line 1, year on line 2
            ],
            tickangle=0,          # never rotate labels (rotation also moves them up/down)
            automargin=False,     # fixed bottom margin -> plot area doesn't resize when the labels change
            title_standoff=8,
            nticks=14,  # zoomed to about a year -> one tick per month; all time -> one per year or two
            showgrid=True, gridcolor=GRID,
        )
        # Fixed axes = the full selected range, so the line grows instead of the chart rescaling
        x_lo = pd.Timestamp(month_start + "-01") - pd.Timedelta(days=10)
        x_hi = pd.Timestamp(month_end + "-01") + pd.Timedelta(days=15)  # points sit on the 1st of each month
        xaxis["range"] = [x_lo.strftime("%Y-%m-%d"), x_hi.strftime("%Y-%m-%d")]
        fig.update_layout(xaxis=xaxis)
        y_max = float(full[ycol].max()) if not full.empty else 1.0
        # y stays fixed so drag/scroll zoom only stretches the time axis
        fig.update_layout(yaxis_range=[0, y_max * 1.08], yaxis_fixedrange=True)
        if anim_end:
            # Dashed "current month" marker. Drawn as a trace (not a shape) so it moves with the transition.
            fig.add_trace(go.Scatter(
                x=[anim_end + "-01", anim_end + "-01"], y=[0, y_max * 1.08], mode="lines",
                line=dict(color=DLSU_GREEN, width=1.5, dash="dash"), hoverinfo="skip", showlegend=False,
                name="Current month",
            ))

    fig.update_layout(
        height=480,
        autosize=True,
        # Keep the user's zoom while the animation / step buttons / filters redraw the chart;
        # a new time range or switching Monthly/Seasonality resets it to the full range.
        uirevision=f"{month_start}|{month_end}|{trend_view}|{metric}",
        dragmode="zoom",
        plot_bgcolor="white",
        paper_bgcolor="white",
        title=dict(font=dict(size=15), x=0.01, xanchor="left", pad=dict(t=0, b=0)),
        yaxis_title=("Total Cases" if trend_view == TREND_SEASON
                     else ("Cases per 100,000 People (per month)" if use_rate else "Reported cases (per month)")),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0,
                    title_text="" if trend_view == TREND_SEASON else "City"),
        margin=dict(l=10, r=16, t=48, b=110),
        font=dict(size=12),
    )
    if transition_ms:
        fig.update_layout(transition=dict(duration=transition_ms, easing="cubic-in-out"))
    return fig


# ---------------------------------------------------------------------------
# FAQ page: a plain list of Q&As from data/faq/dashboard_faq.json
# ---------------------------------------------------------------------------
FAQ_DATA = load_faq()
_URL_RE = re.compile(r"(https?://\S+)")


def _as_segs(item):
    """Normalise a string or [[text, bold], ...] into segments."""
    if item is None:
        return []
    if isinstance(item, str):
        return [[item, False]]
    return item


def _faq_segment(text: str, bold: bool):
    """Text with clickable links; bold runs stay bold."""
    parts = []
    for i, piece in enumerate(_URL_RE.split(text)):
        if not piece:
            continue
        if i % 2 == 1:
            parts.append(html.A(piece, href=piece, target="_blank", rel="noopener noreferrer"))
        else:
            parts.append(piece)
    return html.B(parts) if bold else html.Span(parts)


def _faq_inline(item):
    return [_faq_segment(t, b) for t, b in _as_segs(item)]


def _faq_item(row: dict):
    """One question (bold heading) and its bullet answer."""
    body = []
    if row.get("lead"):
        body.append(html.P(_faq_inline(row["lead"]), className="faq-lead"))
    if row.get("bullets"):
        body.append(html.Ul(
            [html.Li(_faq_inline(item), className="faq-li") for item in row["bullets"]],
            className="faq-ul",
        ))
    for para in row.get("a") or []:
        text = "".join(s[0] for s in _as_segs(para)).strip()
        if text:
            body.append(html.P(_faq_inline(para), className="faq-lead"))
    return html.Div(
        className="faq-item",
        children=[
            html.H2(row["q"], className="faq-q"),
            html.Div(body, className="faq-a"),
        ],
    )


def render_faq():
    """Flat list of the 20 Q&As, in file order, with no sections or extras."""
    items = []
    for block in FAQ_DATA.get("blocks", []):
        if block.get("type") == "table":
            for row in block.get("rows") or []:
                items.append(_faq_item(row))
    return items


def kpi_card(label: str, value_id: str, initial: str) -> html.Div:
    return html.Div(
        className="kpi-item",
        children=[
            html.Div(label, className="kpi-label"),
            html.Div(initial, id=value_id, className="kpi-value"),
        ],
    )


_default_kpis = compute_kpis(VIEW_ALL_CITIES, MONTH_MIN, MONTH_MAX)


# ---------------------------------------------------------------------------
# Views 2-4: drill down, explain, and optional Plan & act
# Tables, layout helpers, figures and callbacks. View 4 is included only when
# INCLUDE_PLAN is True (`python app.py --option all`).
# ---------------------------------------------------------------------------
DATA_EXTRA = Path(__file__).resolve().parent / "data" / "extra"

CITIES = list(CITY_ORDER)          # stack / left-to-right / legend: Mandaluyong, Muntinlupa, Navotas
ADM3_TO_CITY = {"PH137401000": "Mandaluyong", "PH137503000": "Navotas", "PH137603000": "Muntinlupa"}
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
YEARS_ALL = list(range(int(MONTH_MIN[:4]), int(MONTH_MAX[:4]) + 1))

# ---------------------------------------------------------------------------
# Precomputed dengue tables
# ---------------------------------------------------------------------------
_q3 = Q3_DF
_pop = load_city_population()                     # City, Year, Population (WorldPop, ends 2020)
_max_pop_year = int(_pop["Year"].max())
POP = {(r.City, int(r.Year)): float(r.Population) for r in _pop.itertuples()}


def _pop_of(city: str, year: int) -> float:
    return POP.get((city, min(year, _max_pop_year)), np.nan)


DENGUE = _q3[["Month", "Year", "City", "case_total"]].copy()
DENGUE["Mon"] = DENGUE["Month"].str[5:7].astype(int)
DENGUE["Pop"] = [_pop_of(c, y) for c, y in zip(DENGUE["City"], DENGUE["Year"])]
# Year x City and Month-of-year x City case tables
YEAR_CITY = DENGUE.pivot_table(index="Year", columns="City", values="case_total", aggfunc="sum").reindex(YEARS_ALL).fillna(0)
YM_CITY = DENGUE.pivot_table(index=["Year", "Mon"], columns="City", values="case_total", aggfunc="sum").fillna(0)
POP_YC = pd.DataFrame({c: [_pop_of(c, y) for y in YEARS_ALL] for c in CITIES}, index=YEARS_ALL)


def cities_for(view_mode) -> list[str]:
    return [view_mode] if view_mode in CITIES else CITIES


def years_in_range(time_range) -> list[int]:
    tr = time_range or {}
    y0, y1 = int(str(tr.get("start", MONTH_MIN))[:4]), int(str(tr.get("end", MONTH_MAX))[:4])
    return [y for y in YEARS_ALL if y0 <= y <= y1]


def months_in_range(time_range) -> tuple[str, str]:
    tr = time_range or {}
    return str(tr.get("start", MONTH_MIN)), str(tr.get("end", MONTH_MAX))


def is_rate(metric) -> bool:
    return (metric or METRIC_RATE) == METRIC_RATE


def unit(metric) -> str:
    return "cases per 100k" if is_rate(metric) else "cases"


def fmt(v, metric) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.1f}" if is_rate(metric) else f"{v:,.0f}"


def yearly_table(cities, metric) -> pd.DataFrame:
    """Year x City values. Rate mode: each city's cases / population of the selected cities x 100k,
    so the stacked bars add up to the combined rate of the selection."""
    cases = YEAR_CITY[cities]
    if not is_rate(metric):
        return cases
    pop = POP_YC[cities].sum(axis=1)
    return cases.div(pop, axis=0) * 1e5


def year_month_table(cities, metric) -> pd.DataFrame:
    """(Year, Mon) x City values, same rule as yearly_table but with that year's population."""
    cases = YM_CITY[cities]
    if not is_rate(metric):
        return cases
    pop = pd.Series([POP_YC.loc[y, cities].sum() for y in cases.index.get_level_values(0)], index=cases.index)
    return cases.div(pop, axis=0) * 1e5


def year_flags(cities, metric) -> dict:
    """Mean and mean + 1 SD (sample SD) of yearly totals over the full 2008-2022 baseline."""
    tot = yearly_table(cities, metric).sum(axis=1)
    mean, sd = float(tot.mean()), float(tot.std())
    thr = mean + sd
    flags = {int(y): ("spike" if v > thr else "above" if v > mean else "") for y, v in tot.items()}
    return {"total": tot, "mean": mean, "sd": sd, "thr": thr, "flags": flags}


def flag_symbol(flag: str) -> str:
    return " ★" if flag == "spike" else " ▲" if flag == "above" else ""


def year_label(y: int, flag: str) -> str:
    return f"{y}{' ★ spike' if flag == 'spike' else ' ▲ above avg' if flag == 'above' else ''}"


# ---------------------------------------------------------------------------
# Precomputed climate / risk factor tables (Project CCHAIN extra files, 50 barangays)
# ---------------------------------------------------------------------------
def _read(name):
    """Read a CSV from the local data/extra folder. Missing files do not fall back to a download."""
    path = DATA_EXTRA / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{name} was not found. Put it in the data/extra folder ({DATA_EXTRA})."
        )
    return pd.read_csv(path)


LOC3 = _read("location_3cities.csv")
LOC3["City"] = LOC3["adm3_pcode"].map(ADM3_TO_CITY)
B2C = dict(zip(LOC3["adm4_pcode"], LOC3["City"]))
B2NAME = dict(zip(LOC3["adm4_pcode"], LOC3["adm4_en"]))

_atm = _read("climate_atmosphere_monthly_3cities.csv")
_land = _read("climate_land_monthly_3cities.csv")
_air = _read("climate_air_quality_monthly_3cities.csv")
_idx = _read("climate_indices_3cities.csv")
_idx["month"] = _idx["date"].str[:7]
_idx = _idx.replace([np.inf, -np.inf], np.nan)
CLIM_B = (_atm.merge(_land, on=["adm4_pcode", "month"], how="outer")
          .merge(_air, on=["adm4_pcode", "month"], how="outer")
          .merge(_idx[["adm4_pcode", "month", "spi3", "spi6", "pnp"]], on=["adm4_pcode", "month"], how="outer"))
CLIM_B["City"] = CLIM_B["adm4_pcode"].map(B2C)
CLIM_COVERAGE = (CLIM_B["month"].min(), CLIM_B["month"].max())   # full coverage of the files (2003-01 .. 2022-12)
CLIM_B = CLIM_B[CLIM_B["month"].between("2003-01", MONTH_MAX)]
FACTORS = {  # column: (label, unit)
    "pr": ("Rainfall", "mm/day"),
    "spi3": ("SPI-3 (wetness index)", "SPI"),
    "tave": ("Avg temperature", "°C"),
    "tmax": ("Max temperature", "°C"),
    "heat_index": ("Heat index", "°C"),
    "rh": ("Relative humidity", "%"),
    "ndvi": ("Vegetation (NDVI)", "NDVI"),
    "pm25": ("PM2.5", "µg/m³"),
}
FACTOR_DEFS = {  # one-line plain definitions (shown in hover + glossary)
    "pr": "How much rain fell — average per day in the month (mm/day).",
    "spi3": "Were the last 3 months wetter (above 0) or drier (below 0) than normal?",
    "tave": "Average air temperature over the month (day and night).",
    "tmax": "The daytime high temperature, averaged over the month.",
    "heat_index": "The 'feels-like' temperature — heat and humidity combined.",
    "rh": "How moist the air is (%). Higher = more humid, muggy air.",
    "ndvi": "How green the area is, from satellite (higher = more plants and trees).",
    "pm25": "Tiny air-pollution particles (µg/m³) from traffic, smoke and dust.",
}
CLIM_CITY = CLIM_B.groupby(["City", "month"], as_index=False)[list(FACTORS)].mean()

# Barangay centroids for the overlay map
CITY_CENTROIDS = {}
for _f in GEOJSON_CITY["features"]:
    _pt = shape(_f["geometry"]).representative_point()
    CITY_CENTROIDS[_f["properties"]["City"]] = (_pt.y, _pt.x)
CENTROIDS = {}
for f in GEOJSON_BRGY["features"]:
    c = shape(f["geometry"]).representative_point()
    CENTROIDS[f["properties"]["adm4_pcode"]] = (c.y, c.x)

# Static barangay factors (latest snapshot of each file)
def _latest(df):
    df = df.copy()
    return df.sort_values("date").groupby("adm4_pcode").tail(1)


_wp = _latest(_read("worldpop_population_3cities.csv"))[["adm4_pcode", "pop_count_total"]]
_san = _latest(_read("osm_poi_sanitation_3cities.csv"))
_noah = _latest(_read("project_noah_hazards_3cities.csv"))
_bld = _latest(_read("google_open_buildings_3cities.csv"))
_rwi = _latest(_read("tm_relative_wealth_index_3cities.csv"))
_doh = _latest(_read("geoportal_doh_poi_health_3cities.csv"))
_wb = _latest(_read("osm_poi_water_body_3cities.csv"))
STATIC = LOC3[["adm4_pcode", "adm4_en", "City", "brgy_total_area"]].merge(_wp, on="adm4_pcode", how="left")
STATIC = STATIC.merge(_san[["adm4_pcode", "toilet_count", "drinking_water_count", "waste_basket_count",
                            "wastewater_plant_count"]], on="adm4_pcode", how="left")
STATIC = STATIC.merge(_noah[["adm4_pcode", "pct_area_flood_hazard_25yr_med", "pct_area_flood_hazard_25yr_high"]],
                      on="adm4_pcode", how="left")
STATIC = STATIC.merge(_bld[["adm4_pcode", "google_bldgs_count", "google_bldgs_pct_built_up_area"]], on="adm4_pcode", how="left")
STATIC = STATIC.merge(_rwi[["adm4_pcode", "rwi_mean"]], on="adm4_pcode", how="left")
STATIC = STATIC.merge(_doh[["adm4_pcode", "doh_brgy_health_station_nearest"]], on="adm4_pcode", how="left")
STATIC = STATIC.merge(_wb[["adm4_pcode", "osm_canal_nearest", "osm_drain_nearest"]], on="adm4_pcode", how="left")
_p10k = STATIC["pop_count_total"] / 1e4
STATIC["sanitation_per10k"] = (STATIC[["toilet_count", "drinking_water_count", "waste_basket_count"]].sum(axis=1)) / _p10k
STATIC["flood25_medhigh"] = STATIC["pct_area_flood_hazard_25yr_med"] + STATIC["pct_area_flood_hazard_25yr_high"]
STATIC["bldg_per_km2"] = STATIC["google_bldgs_count"] / STATIC["brgy_total_area"]
STATIC["pop_density"] = STATIC["pop_count_total"] / STATIC["brgy_total_area"]
STATIC["canal_drain_nearest"] = STATIC[["osm_canal_nearest", "osm_drain_nearest"]].min(axis=1)
_san_x = _san[["adm4_pcode", "recycling_count", "waste_transfer_station_count", "sanitary_dump_station_count",
               "water_works_count", "water_well_count", "water_tower_count"]]
_iso = _latest(_read("mapbox_health_facility_brgy_isochrones_3cities.csv"))
STATIC = STATIC.merge(_san_x, on="adm4_pcode", how="left")
STATIC = STATIC.merge(_iso[["adm4_pcode", "brgy_healthcenter_pop_reached_pct_5min",
                            "brgy_healthcenter_pop_reached_pct_15min"]], on="adm4_pcode", how="left")
STATIC = STATIC.merge(_wb[["adm4_pcode", "osm_river_nearest", "osm_stream_nearest"]], on="adm4_pcode", how="left")
STATIC = STATIC.merge(_noah[["adm4_pcode", "pct_area_flood_hazard_5yr_med", "pct_area_flood_hazard_5yr_high"]],
                      on="adm4_pcode", how="left")
STATIC["flood5_medhigh"] = STATIC["pct_area_flood_hazard_5yr_med"] + STATIC["pct_area_flood_hazard_5yr_high"]
STATIC["n_toilet"] = STATIC["toilet_count"].fillna(0)
STATIC["n_water"] = STATIC[["drinking_water_count", "water_works_count", "water_well_count",
                            "water_tower_count"]].fillna(0).sum(axis=1)
STATIC["n_waste"] = STATIC[["waste_basket_count", "recycling_count", "waste_transfer_station_count",
                            "sanitary_dump_station_count", "wastewater_plant_count"]].fillna(0).sum(axis=1)
STATIC["n_sanit"] = STATIC[["n_toilet", "n_water", "n_waste"]].sum(axis=1)
STATIC["pct_not_15min"] = 100 - STATIC["brgy_healthcenter_pop_reached_pct_15min"]
STATIC["waterway_nearest"] = STATIC[["osm_canal_nearest", "osm_drain_nearest", "osm_river_nearest",
                                     "osm_stream_nearest"]].min(axis=1)
SANIT_TYPES = [("n_toilet", "Public toilets"), ("n_water", "Water supply points"), ("n_waste", "Waste & recycling points")]
# Conditions used by the report card and the barangay focus chart.
# key: (label, unit, higher_is_worse, aggregation)  aggregation: "per100k" (sum / pop), "wavg" (pop-weighted), "dens"
STATIC["n_tw"] = STATIC["n_toilet"] + STATIC["n_water"]
CONDITIONS = {
    # key: (label, unit shown in the card / axis, phrase used in sentences, higher_is_worse, aggregation)
    "n_tw": ("Toilets & water points", "per 100k people", "toilets & water points per 100k people", False, "per100k"),
    "flood25_medhigh": ("Flood-prone land", "% of area", "of its land flood-prone", True, "wavg"),
    "pop_density": ("Crowding", "people per km²", "people per km²", True, "dens"),
    "google_bldgs_pct_built_up_area": ("Built-up land", "% of area", "of its land built up", True, "wavg"),
    "pct_not_15min": ("Far from health centre", "% >15 min away", "of residents more than 15 min from a health centre",
                      True, "wavg"),
    "doh_brgy_health_station_nearest": ("Distance to health station", "metres", "to the nearest health station",
                                        True, "wavg"),
}


# ---------------------------------------------------------------------------
# Small layout helpers
# ---------------------------------------------------------------------------
def step_header(n: int, name: str, question: str, subtitle: str = ""):
    body = [
        html.Div(f"View {n} · {name}", className="step-kicker"),
        html.H2(question, className="step-question"),
    ]
    if subtitle:
        body.append(html.P(subtitle, className="step-sub"))
    return html.Div(
        className="step-head",
        children=[
            html.Div(str(n), className="step-badge"),
            html.Div(body),
        ],
    )


def intro_banner():
    return html.Div(
        id="journey-intro",
        className="journey-intro",
        children=[
            html.Div([
                html.H3("Who this is for and what it helps decide"),
                html.P([
                    html.B("City Health Offices (CHO / CESU) and DOH dengue surveillance staff"),
                    " in Mandaluyong, Muntinlupa and Navotas, plus the ",
                    html.B("City Environment and Natural Resources Office (CENRO)"),
                    " and ",
                    html.B("City Engineering"),
                    " (waste management and drainage declogging). Surveillance records (PIDSR) and climate data sit in "
                    "separate tables, so it is hard to tell whether this year is unusual, which months need action, "
                    "and what conditions go with outbreaks. This dashboard walks through that decision in "
                    + ("four views:" if INCLUDE_PLAN else "three views:"),
                ]),
            ], className="journey-intro-text"),
            html.Ol(className="journey-intro-steps", children=[
                html.Li([html.B("Overview: "), "how big is the problem, where and when?"]),
                html.Li([html.B("Drill down: "), "in a chosen year, which months went above normal?"]),
                html.Li([html.B("Explain: "), "which conditions (rain, heat, sanitation, flooding) go with dengue?"]),
            ] + ([html.Li([html.B("Plan & act: "), "when should vector control and surge plans start?"])]
                 if INCLUDE_PLAN else [])),
            html.P("Use the header controls (city, time range, Rate / 100k vs Total cases) — they update every view. "
                   "Rates compare risk between cities of different size; total cases size the workload "
                   "(beds, test kits, field teams).", className="journey-intro-note"),
        ],
    )


def _graph(gid, height, **kw):
    return dcc.Graph(id=gid, config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
                     style={"height": f"{height}px"}, **kw)


def plan_section():
    """View 4 Plan & act (only with --option all)."""
    return (
            # ---- View 4 -----------------------------------------------------------------------
            html.Div(className="step-section", children=[
                step_header(4, "Plan & act", "When should we prepare?"),
                html.Div(className="step-grid-2", children=[
                    html.Div(className="viz-card", children=[
                        html.H3("Year × month heatmap", className="viz-title"),
                        dcc.Graph(id="j-heatmap", config={"displayModeBar": False}, style={"height": "520px"}),
                    ]),
                    html.Div(className="viz-card", children=[
                        html.H3("Planning calendar", className="viz-title"),
                        html.Div(id="j-calendar", className="j-calendar"),
                    ]),
                ]),
            ])
    )


def journey_sections():
    """Views 2-3, plus View 4 when INCLUDE_PLAN (View 1 is the existing overview in app.py)."""
    return html.Div(
        id="journey-steps",
        children=[
            dcc.Store(id="j-year", data=2019),
            # ---- View 2 -----------------------------------------------------------------------
            html.Div(className="step-section", children=[
                step_header(2, "Drill down", "Which months needed intervention in that year?"),
                html.Div(className="viz-card", children=[
                    html.Div(className="j-controls", children=[
                        html.Label("Year", className="j-label"),
                        dcc.Dropdown(id="j-year-dd", clearable=False, value=2019, className="j-year-dd"),
                        html.Span("Quick pick:", className="j-label"),
                        html.Div(id="j-chips", className="j-chips"),
                    ]),
                    _graph("j-drill", 420),
                ]),
            ]),
            # ---- View 3 -----------------------------------------------------------------------
            html.Div(className="step-section", children=[
                step_header(3, "Explain", "What conditions go with dengue?"),
                html.Div(className="step-grid-2", children=[
                    html.Div(className="viz-card", children=[
                        html.H3("Rainfall vs dengue: typical year", className="viz-title"),
                        _graph("j-rain", 400),
                    ]),
                    html.Div(className="viz-card", children=[
                        html.Div(className="viz-head-row", children=[
                            html.H3("Precipitation vs dengue map", className="viz-title"),
                            html.Div(className="j-inline", children=[
                                dcc.RadioItems(id="j-map-layer", value="pr", inline=True,
                                               className="metric-radios viz-head-radios",
                                               options=[{"label": "Rainfall", "value": "pr"},
                                                        {"label": "SPI-3", "value": "spi3"},
                                                        {"label": "None", "value": "none"}]),
                                dcc.Dropdown(id="j-map-month", value=0, clearable=False, className="j-month-dd",
                                             options=[{"label": "All months", "value": 0}]
                                             + [{"label": m, "value": i + 1} for i, m in enumerate(MONTHS)]),
                            ]),
                        ]),
                        _graph("j-map", 420),
                    ]),
                ]),
                html.Div(className="step-grid-2", children=[
                    html.Div(className="viz-card", children=[
                        html.H3("Wet months vs dry months", className="viz-title"),
                        _graph("j-wet", 360),
                    ]),
                    html.Div(className="viz-card", children=[
                        html.H3("Humidity and temperature through the year", className="viz-title"),
                        _graph("j-wx", 360),
                    ]),
                ]),
                html.Div(className="viz-card", children=[
                    html.H3("Big rain years vs big dengue years", className="viz-title"),
                    _graph("j-yrs", 380),
                ]),
                html.Div(className="j-subhead", children=[
                    html.H3("Neighbourhood conditions: sanitation, flooding, crowding, health access",
                            className="j-subhead-title"),
                ]),
                html.Div(className="step-grid-2", children=[
                    html.Div(className="viz-card", children=[
                        html.H3("City report card", className="viz-title"),
                        _graph("j-card", 330),
                    ]),
                    html.Div(className="viz-card", children=[
                        html.H3("Sanitation: what's mapped per 100k people", className="viz-title"),
                        _graph("j-san", 330),
                    ]),
                ]),
                html.Div(className="step-grid-2", children=[
                    html.Div(className="viz-card", children=[
                        html.H3("Flooding and standing water", className="viz-title"),
                        _graph("j-flood", 330),
                    ]),
                    html.Div(className="viz-card", children=[
                        html.H3("Crowding and health access", className="viz-title"),
                        _graph("j-crowd", 330),
                    ]),
                ]),
            ]),
        ] + ([plan_section()] if INCLUDE_PLAN else []),
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _base_layout(fig, height, **kw):
    fig.update_layout(height=height, plot_bgcolor="white", paper_bgcolor="white", font=dict(size=12),
                      margin=dict(l=10, r=16, t=40, b=40),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), **kw)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def _other_years_stats(cities, metric, year):
    ym = year_month_table(cities, metric).sum(axis=1).unstack("Mon").reindex(columns=range(1, 13))
    others = ym.drop(index=year, errors="ignore")
    return ym, others.mean(), others.std()


def drill_figure(cities, metric, year):
    ymc = year_month_table(cities, metric)
    ym, avg, sd = _other_years_stats(cities, metric, year)
    thr = avg + sd
    fig = go.Figure()
    if year not in ym.index:
        return _base_layout(fig, 420)
    cur = ymc.loc[year].reindex(range(1, 13)).fillna(0)
    tot = cur.sum(axis=1)
    above = [m for m in range(1, 13) if tot[m] > thr[m]]
    for m in above:
        fig.add_vrect(x0=m - 0.5, x1=m + 0.5, fillcolor=DENGUE_SOFT_FILL, opacity=0.55, line_width=0, layer="below")
    for c in cities:
        fig.add_bar(x=list(range(1, 13)), y=cur[c], name=c, marker_color=CITY_COLORS[c],
                    legendrank=CITY_ORDER.index(c) + 1,
                    hovertemplate=f"{c}<br>%{{customdata}} {year}: %{{y:,.{1 if is_rate(metric) else 0}f}}<extra></extra>",
                    customdata=MONTHS)
    fig.add_scatter(x=list(range(1, 13)), y=avg.values, mode="lines+markers", name="Average of other years",
                    line=dict(color=INK, dash="dash", width=2), marker=dict(size=6, color=INK), legendrank=10)
    fig.add_scatter(x=list(range(1, 13)), y=thr.values, mode="lines", name="Threshold: average + 1 SD (heuristic)",
                    line=dict(color=DENGUE_DARK, dash="dot", width=2), legendrank=11)
    ymax = max(float(tot.max()), float(thr.max())) * 1.18
    if above:
        fig.add_scatter(x=above, y=[tot[m] + ymax * 0.04 for m in above], mode="markers", name="above threshold",
                        marker=dict(symbol="triangle-down", size=13, color=DENGUE_DARK), hoverinfo="skip",
                        legendrank=12)
    _base_layout(fig, 420, barmode="stack")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"))
    fig.update_layout(title=dict(text=f"{year}: monthly dengue vs other years ({unit(metric)})", x=0, font=dict(size=14)),
                      margin=dict(t=80))
    fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS, title="Month")
    fig.update_yaxes(range=[0, ymax], title=("Cases per 100,000 people" if is_rate(metric) else "Reported cases"))

    who = "all 3 cities" if len(cities) == 3 else cities[0]
    pk = int(tot.idxmax())
    gaps = (tot - avg).sort_values(ascending=False)
    gaps = gaps[gaps > 0].head(3)
    sign = lambda v: f"+{fmt(v, metric)}"
    callout = [
        html.B(f"{year} ({who}): "),
        f"peak in {MONTHS_FULL[pk - 1]} with {fmt(tot[pk], metric)} vs an average of {fmt(avg[pk], metric)} in other years. ",
        html.Br(),
        html.B("Months above the threshold: "),
        (", ".join(MONTHS[m - 1] for m in above) or "none") + ". ",
        html.Br(),
        html.B("Largest gaps above the average: "),
        (", ".join(f"{MONTHS[m - 1]} ({sign(v)})" for m, v in gaps.items()) or "none") + ".",
    ]
    return fig


def heatmap_figure(cities, metric, years, sel_year):
    ym = year_month_table(cities, metric).sum(axis=1).unstack("Mon").reindex(columns=range(1, 13))
    ym = ym.loc[[y for y in ym.index if y in years]]
    fl = year_flags(cities, metric)["flags"]
    labels = [f"{y}{flag_symbol(fl.get(int(y), ''))}" for y in ym.index]
    dec = 1 if is_rate(metric) else 0
    text = [[f"{v:,.{dec}f}" for v in row] for row in ym.values]
    fig = go.Figure(go.Heatmap(
        z=ym.values, x=MONTHS, y=labels, colorscale=SCALE_DENGUE, text=text, texttemplate="%{text}",
        textfont=dict(size=10), colorbar=dict(title=("rate/100k" if is_rate(metric) else "cases"), thickness=12),
        hovertemplate="%{y} %{x}: %{text}<extra></extra>", xgap=1, ygap=1,
    ))
    if sel_year in list(ym.index):
        i = list(ym.index).index(sel_year)
        fig.add_shape(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=i - 0.5, y1=i + 0.5,
                      line=dict(color=GREEN, width=3))
    _base_layout(fig, 520)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=30))
    fig.update_yaxes(autorange="reversed", type="category", gridcolor="white")
    return fig


def calendar_cards(cities, metric, years):
    ym = year_month_table(cities, metric).sum(axis=1).unstack("Mon").reindex(columns=range(1, 13))
    ym = ym.loc[[y for y in ym.index if y in years]]
    avg = ym.mean() if len(ym) else pd.Series(0, index=range(1, 13))
    peaks = list(avg.sort_values(ascending=False).index[:3])
    first = min(peaks)
    prepare = [((first - k - 1) % 12) + 1 for k in (2, 1)]
    prepare = [m for m in prepare if m not in peaks]
    mx = float(avg.max()) or 1
    cards = []
    for m in range(1, 13):
        tag = "PEAK" if m in peaks else "PREPARE" if m in prepare else ""
        cards.append(html.Div(className=f"j-cal-card {'j-peak' if tag == 'PEAK' else 'j-prep' if tag else ''}", children=[
            html.Div([html.Span(MONTHS[m - 1], className="j-cal-m"), html.Span(tag, className="j-cal-tag") if tag else None],
                     className="j-cal-top"),
            html.Div(fmt(avg[m], metric), className="j-cal-v"),
            html.Div(f"avg {unit(metric)}/month", className="j-cal-u"),
            html.Div(className="j-cal-bar", children=html.Div(style={"width": f"{avg[m] / mx * 100:.0f}%"})),
        ]))
    yrs = f"{years[0]}–{years[-1]}" if years else "—"
    sub = f"Average per calendar month over {yrs} ({len(years)} years), {'all 3 cities' if len(cities) == 3 else cities[0]}."
    pk_names = ", ".join(MONTHS_FULL[m - 1] for m in sorted(peaks))
    prep_names = " and ".join(MONTHS_FULL[m - 1] for m in prepare) or "the month before"
    text = [
        html.B("Peak season: "), f"{pk_names} (highest average). ",
        html.B("Prepare in "), f"{prep_names}: ",
        "search-and-destroy of breeding sites, clean-up drives before the rains, community messaging, "
        "stocking NS1 test kits and IV fluids, and hospital surge plans. ",
        html.Br(),
        html.I("The 1–2 month lead time is a planning heuristic based on this data, not an official DOH guideline."),
    ]
    return cards


def _dengue_series(cities, metric, m0, m1):
    d = DENGUE[DENGUE["City"].isin(cities) & DENGUE["Month"].between(m0, m1)]
    g = d.groupby("Month").agg(cases=("case_total", "sum"), pop=("Pop", "sum"))
    return (g["cases"] / g["pop"] * 1e5) if is_rate(metric) else g["cases"].astype(float)


def _climate_series(cities, col, m0="2003-01", m1=MONTH_MAX):
    c = CLIM_CITY[CLIM_CITY["City"].isin(cities) & CLIM_CITY["month"].between(m0, m1)]
    return c.groupby("month")[col].mean()




def rain_figure(cities, metric, m0, m1):
    den = _dengue_series(cities, metric, m0, m1)
    rain = _climate_series(cities, "pr")
    du = unit(metric)
    d = den.groupby(pd.PeriodIndex(den.index, freq="M").month).mean().reindex(range(1, 13))
    r = rain[(rain.index >= m0) & (rain.index <= m1)]
    r = r.groupby(pd.PeriodIndex(r.index, freq="M").month).mean().reindex(range(1, 13))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.5, 0.5])
    fig.add_bar(x=MONTHS, y=r.values, name="Rainfall, average (mm/day)", marker_color=RAIN, opacity=0.8,
                hovertemplate="%{x}: on average %{y:.1f} mm of rain per day<extra></extra>", row=1, col=1)
    fig.add_bar(x=MONTHS, y=d.values, name=f"Dengue, average ({du})", marker_color=DENGUE_C, opacity=0.85,
                hovertemplate="%{x}: on average %{y:,.1f} " + du + "<extra></extra>", row=2, col=1)
    rpk, dpk = int(r.idxmax()), int(d.idxmax())
    for row, mi, val, col, lab in ((1, rpk, r.max(), RAIN, "rain peaks"), (2, dpk, d.max(), DENGUE_DARK, "dengue peaks")):
        fig.add_annotation(x=MONTHS[mi - 1], y=val, text=f"{lab}: {MONTHS[mi - 1]}", showarrow=False, yshift=10,
                           font=dict(size=11, color=col), row=row, col=1)
    fig.update_yaxes(title_text="Rain (mm/day)", rangemode="tozero", title_font=dict(color=RAIN), row=1, col=1)
    fig.update_yaxes(title_text=("Dengue per 100k" if is_rate(metric) else "Dengue cases"), rangemode="tozero",
                     title_font=dict(color=DENGUE_DARK), row=2, col=1)
    fig.update_yaxes(range=[0, float(r.max()) * 1.18], row=1, col=1)
    fig.update_yaxes(range=[0, float(d.max()) * 1.18], row=2, col=1)
    _base_layout(fig, 400)
    fig.update_layout(margin=dict(t=30, r=16), bargap=0.15, hovermode="x unified", uirevision=f"{m0}{m1}")
    gap = (dpk - rpk) % 12
    later = (f"about {gap} month{'s' if gap != 1 else ''} later in {MONTHS[dpk - 1]}" if gap
             else f"in the same month ({MONTHS[dpk - 1]})")
    note = [html.B(f"Rain peaks in {MONTHS[rpk - 1]}, dengue peaks {later}. "),
            f"Each bar is the average for that calendar month over {m0[:4]}–{m1[:4]}, so this is a typical year."]
    return fig


def map_figure(cities, metric, m0, m1, layer, cal_month):
    d = DENGUE[DENGUE["City"].isin(cities) & DENGUE["Month"].between(m0, m1)]
    if cal_month:
        d = d[d["Mon"] == cal_month]
    g = d.groupby("City").agg(cases=("case_total", "sum"), pop=("Pop", "mean"), n=("Month", "nunique")).reset_index()
    g["rate"] = g["cases"] / g["n"].clip(lower=1) / g["pop"] * 1e5
    col = "rate" if is_rate(metric) else "cases"
    fig = go.Figure(go.Choroplethmap(
        geojson=GEOJSON_CITY, locations=g["City"], featureidkey="properties.City", z=g[col],
        colorscale=SCALE_DENGUE, marker_opacity=0.65, marker_line_width=1.5, marker_line_color=AXIS,
        colorbar=dict(title=("Dengue<br>avg monthly<br>rate/100k" if is_rate(metric) else "Dengue<br>cases"),
                      x=0.0, xanchor="left", thickness=10, len=0.5),
        customdata=np.stack([g["cases"], g["rate"]], axis=-1),
        hovertemplate="%{location}<br>cases: %{customdata[0]:,}<br>avg monthly rate/100k: %{customdata[1]:.1f}<extra></extra>",
    ))
    if layer != "none":
        c = CLIM_B[CLIM_B["City"].isin(cities) & CLIM_B["month"].between(m0, m1)].copy()
        if cal_month:
            c = c[c["month"].str[5:7].astype(int) == cal_month]
        b = c.groupby("City")[layer].mean().reset_index()
        b["lat"] = b["City"].map(lambda k: CITY_CENTROIDS[k][0])
        b["lon"] = b["City"].map(lambda k: CITY_CENTROIDS[k][1])
        b["name"] = b["City"]
        v = b[layer]
        if layer == "pr":
            size = 22 + 18 * (v - v.min()) / ((v.max() - v.min()) or 1)
            cs, cmid, title = SCALE_RAIN, None, "Rainfall<br>mm/day"
        else:
            size = 22 + 14 * v.abs() / (v.abs().max() or 1)
            cs, cmid, title = SCALE_SPI, 0, "SPI-3"
        fig.add_trace(go.Scattermap(
            lat=b["lat"], lon=b["lon"], mode="markers", text=b["name"], customdata=v,
            marker=dict(size=size, color=v, colorscale=cs, cmid=cmid, opacity=0.85, showscale=True,
                        colorbar=dict(title=title, x=1.0, xanchor="right", thickness=10, len=0.5)),
            hovertemplate=f"%{{text}} (city average)<br>{FACTORS[layer][0]}: %{{customdata:.2f}}<extra></extra>",
        ))
    center = {"Navotas": (14.666, 120.942, 12.3), "Mandaluyong": (14.583, 121.040, 12.8),
              "Muntinlupa": (14.408, 121.035, 11.6)}
    lat, lon, z = center[cities[0]] if len(cities) == 1 else (14.53, 121.0, 9.5)
    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=lat, lon=lon), zoom=z),
                      height=420, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white", showlegend=False,
                      uirevision=f"{'-'.join(cities)}")
    return fig


def _ratio_words(a, b):
    if not b or np.isnan(b) or b <= 0:
        return ""
    k = a / b
    return f"about {k:.1f} times" if k >= 1.15 else ("about the same as" if k > 0.87 else f"about {1 / k:.1f} times less than")


def wet_figure(cities, metric, m0, m1):
    """Average dengue in months grouped by LAST month's rainfall (low / medium / high thirds)."""
    den = _dengue_series(cities, metric, m0, m1)
    rain = _climate_series(cities, "pr")
    last = rain.copy()
    last.index = [str(pd.Period(m, "M") + 1) for m in last.index]
    j = pd.concat([den.rename("d"), last.rename("r")], axis=1).dropna()
    du = unit(metric)
    fig = go.Figure()
    if len(j) < 6:
        return _base_layout(fig, 360)
    j["grp"] = pd.qcut(j["r"], 3, labels=["Low rain", "Medium rain", "High rain"])
    g = j.groupby("grp", observed=False).agg(d=("d", "mean"), lo=("r", "min"), hi=("r", "max"), n=("d", "size"))
    labels = [f"{k}<br><span style='font-size:10px'>last month {r.lo:.1f}–{r.hi:.1f} mm/day</span>"
              for k, r in g.iterrows()]
    fmtv = "{:,.1f}" if is_rate(metric) else "{:,.0f}"
    fig.add_bar(x=labels, y=g["d"], marker_color=WET_DRY,
                text=[fmtv.format(v) for v in g["d"]], textposition="outside", cliponaxis=False,
                customdata=np.stack([g["n"], g["lo"], g["hi"]], axis=-1),
                hovertemplate="%{x}<br>Average dengue: %{y:,.1f} " + du +
                              "<br>%{customdata[0]} months<extra></extra>")
    _base_layout(fig, 360)
    fig.update_layout(showlegend=False, margin=dict(t=30), bargap=0.35)
    fig.update_yaxes(title=("Average dengue per 100k (monthly)" if is_rate(metric) else "Average dengue cases per month"),
                     rangemode="tozero", range=[0, float(g["d"].max()) * 1.18])
    hi, lo = float(g["d"].iloc[2]), float(g["d"].iloc[0])
    note = [html.B(f"After the rainiest months, dengue averaged {fmtv.format(hi)} {du} a month — "
                   f"{_ratio_words(hi, lo)} the months after the driest ({fmtv.format(lo)}).")]
    return fig


WX_PANELS = [("pr", "Rainfall (mm/day)", RAIN), ("rh", "Humidity (%)", HUMIDITY),
             ("tave", "Avg temperature (°C)", TEMP), (None, "Dengue", DENGUE_C)]


def weather_year_figure(cities, metric, m0, m1):
    den = _dengue_series(cities, metric, m0, m1)
    d = den.groupby(pd.PeriodIndex(den.index, freq="M").month).mean().reindex(range(1, 13))
    # dengue season = the run of above-average months around the peak month (wrapping round the year end)
    above = {m for m in range(1, 13) if d[m] > d.mean()}
    season = []
    if d.notna().any():
        pk = int(d.idxmax())
        lo = hi = pk
        while ((lo - 2) % 12) + 1 in above and len(season) < 12 and ((lo - 2) % 12) + 1 != pk:
            lo = ((lo - 2) % 12) + 1
        while (hi % 12) + 1 in above and (hi % 12) + 1 != lo:
            hi = (hi % 12) + 1
        m = lo
        while True:
            season.append(m)
            if m == hi:
                break
            m = (m % 12) + 1
    du = unit(metric)
    titles = [lab if col else f"Dengue ({du})" for col, lab, _ in WX_PANELS]
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.16, horizontal_spacing=0.1,
                        subplot_titles=titles)
    vals = {}
    for i, (col, lab, colr) in enumerate(WX_PANELS):
        r, c = i // 2 + 1, i % 2 + 1
        if col:
            sr = _climate_series(cities, col, m0, m1)
            y = sr.groupby(pd.PeriodIndex(sr.index, freq="M").month).mean().reindex(range(1, 13))
        else:
            y = d
        vals[col] = y
        fig.add_scatter(x=MONTHS, y=y.values, mode="lines+markers", line=dict(color=colr, width=2.2),
                        marker=dict(size=5), showlegend=False, fill=("tozeroy" if col in ("pr", None) else None),
                        hovertemplate="%{x}: %{y:.1f}" + ("" if col else " " + du) + "<extra>" + titles[i] + "</extra>",
                        row=r, col=c)
        if col in ("rh", "tave"):
            lo, hi = float(y.min()), float(y.max())
            pad = max((hi - lo) * 0.25, 0.5)
            fig.update_yaxes(range=[lo - pad, hi + pad], row=r, col=c)
        else:
            fig.update_yaxes(rangemode="tozero", row=r, col=c)
    # shade dengue-season months (contiguous runs) on every panel
    runs, cur = [], []
    for m in range(1, 13):
        if m in season:
            cur.append(m)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    order = season
    for run in runs:
        for i in range(4):
            fig.add_vrect(x0=run[0] - 1.5, x1=run[-1] - 0.5, fillcolor=DENGUE_SOFT, line_width=0,
                          layer="below", row=i // 2 + 1, col=i % 2 + 1)
    _base_layout(fig, 360)
    fig.update_layout(margin=dict(t=40, b=30), hovermode="x")
    fig.update_xaxes(tickvals=MONTHS[::2], tickfont=dict(size=10))
    fig.update_annotations(font=dict(size=12, color=MUTED))
    ins = [m - 1 for m in season]
    outs = [m - 1 for m in range(1, 13) if m not in season]
    def avg(col, idx):
        return float(np.nanmean(vals[col].values[idx])) if idx else np.nan
    if not season:
        return fig
    span = f"{MONTHS[order[0] - 1]}–{MONTHS[order[-1] - 1]}" if len(order) > 1 else MONTHS[order[0] - 1]
    ti, to = avg('tave', ins), avg('tave', outs)
    temp = (f"Temperature barely changes ({ti:.1f} vs {to:.1f} °C), so heat alone isn't the driver."
            if abs(ti - to) < 1.5 else f"Temperature: {ti:.1f} vs {to:.1f} °C.")
    note = [html.B(f"Dengue season ({span}) is the wettest, most humid stretch: "),
            f"rain {avg('pr', ins):.1f} vs {avg('pr', outs):.1f} mm/day and humidity {avg('rh', ins):.0f}% vs "
            f"{avg('rh', outs):.0f}% in the other months. " + temp]
    return fig


def years_figure(cities, metric, m0, m1):
    years = [y for y in range(int(m0[:4]), int(m1[:4]) + 1)]
    fl = year_flags(cities, metric)
    dy = yearly_table(cities, metric).sum(axis=1).reindex(years)
    rain = _climate_series(cities, "pr", m0, m1)
    rr = rain[pd.PeriodIndex(rain.index, freq="M").month.isin(range(6, 12))]
    ry = rr.groupby(rr.index.str[:4].astype(int)).mean().reindex(years)
    du = "per 100k (year)" if is_rate(metric) else "cases (year)"
    flags = [fl["flags"].get(y, "") for y in years]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.45, 0.55])
    fig.add_bar(x=years, y=ry.values, marker_color=[RAIN if f == "spike" else RAIN_LIGHT for f in flags],
                hovertemplate="%{x} rainy season: %{y:.1f} mm/day<extra></extra>", showlegend=False, row=1, col=1)
    fig.add_hline(y=float(ry.mean()), line=dict(color=RAIN_DARK, width=1, dash="dot"), row=1, col=1,
                  annotation_text="average", annotation_position="top left", annotation_font=dict(size=10))
    fig.add_bar(x=years, y=dy.values, marker_color=[DENGUE_DARK if f == "spike" else DENGUE_LIGHT for f in flags],
                text=["★" if f == "spike" else "" for f in flags], textposition="outside", cliponaxis=False,
                hovertemplate="%{x} dengue: %{y:,.0f} " + du + "<extra></extra>", showlegend=False, row=2, col=1)
    fig.update_yaxes(title_text="Rain (mm/day)", rangemode="tozero", title_font=dict(color=RAIN), row=1, col=1)
    fig.update_yaxes(title_text=("Dengue per 100k" if is_rate(metric) else "Dengue cases"), rangemode="tozero",
                     range=[0, float(np.nanmax(dy.values)) * 1.15], title_font=dict(color=DENGUE_DARK), row=2, col=1)
    _base_layout(fig, 400)
    fig.update_layout(margin=dict(t=20), bargap=0.25)
    fig.update_xaxes(dtick=1, tickangle=0, tickfont=dict(size=10), row=2, col=1)
    spikes = [y for y, f in zip(years, flags) if f == "spike" and not np.isnan(ry.get(y, np.nan))]
    if not spikes:
        return fig
    avg = float(ry.mean())
    rank = ry.rank(ascending=False)
    parts = [f"{y}: {ry[y]:.1f} mm/day ({(ry[y] / avg - 1) * 100:+.0f}% vs average, #{int(rank[y])} wettest of {ry.notna().sum()})"
             for y in spikes]
    wet_spikes = [y for y in spikes if ry[y] > avg]
    lead = ("Spike years had wetter-than-usual rainy seasons" if len(wet_spikes) == len(spikes)
            else "Some spike years were wet, others were not" if wet_spikes
            else "Spike years were not unusually wet")
    tail = "" if len(wet_spikes) == len(spikes) else ". Rain sets up the season, but it doesn't explain every big year on its own."
    return fig


def city_dengue(metric, m0, m1) -> pd.Series:
    d = DENGUE[DENGUE["Month"].between(m0, m1)]
    g = d.groupby("City").agg(cases=("case_total", "sum"), pop=("Pop", "mean"), n=("Month", "nunique"))
    return (g["cases"] / g["n"].clip(lower=1) / g["pop"] * 1e5) if is_rate(metric) else g["cases"].astype(float)


def _dengue_lbl(metric):
    return "avg monthly dengue per 100k" if is_rate(metric) else "dengue cases in range"


def city_conditions() -> pd.DataFrame:
    rows = {}
    for c, g in STATIC.groupby("City"):
        pop = g["pop_count_total"].fillna(0)
        r = {}
        for k, (_, _, _, _, how) in CONDITIONS.items():
            v = g[k]
            if how == "per100k":
                r[k] = v.fillna(0).sum() / pop.sum() * 1e5
            elif how == "dens":
                r[k] = pop.sum() / g["brgy_total_area"].sum()
            else:
                ok = v.notna()
                r[k] = float(np.average(v[ok], weights=pop[ok])) if pop[ok].sum() > 0 else float(v.mean())
        for k, _ in SANIT_TYPES:
            r[k] = g[k].fillna(0).sum() / pop.sum() * 1e5
        r["flood5_medhigh"] = float(np.average(g["flood5_medhigh"].fillna(0), weights=pop))
        r["flood_high"] = float(np.average(g["pct_area_flood_hazard_25yr_high"].fillna(0), weights=pop))
        r["flood_med"] = float(np.average(g["pct_area_flood_hazard_25yr_med"].fillna(0), weights=pop))
        r["pop"] = pop.sum()
        rows[c] = r
    return pd.DataFrame(rows).T


CITY_COND = city_conditions()
CITY_ALPHA = lambda c, sel: 1.0 if (not sel or c in sel) else 0.3


def _fmt_cond(k, v):
    if k in ("pop_density",):
        return f"{v:,.0f}"
    if k in ("doh_brgy_health_station_nearest", "waterway_nearest"):
        return f"{v:,.0f} m"
    if k.startswith("n_"):
        return f"{v:.1f}"
    return f"{v:.0f}%"


def _order(metric, m0, m1):
    """Dengue values plus a stable city order (Mandaluyong, Muntinlupa, Navotas)."""
    den = city_dengue(metric, m0, m1).reindex(CITIES)
    return den, list(CITIES)


def _sel(view_mode):
    return [view_mode] if view_mode in CITIES else []


def report_card_figure(metric, m0, m1, view_mode):
    den, order = _order(metric, m0, m1)
    keys = list(CONDITIONS)
    cols = ["Dengue"] + [CONDITIONS[k][0] for k in keys]
    z, txt, hov = [], [], []
    for c in order:
        zr, tr, hr = [], [], []
        dvals = den.values
        zr.append((den[c] - dvals.min()) / (np.ptp(dvals) or 1))
        tr.append(f"<b>{den[c]:,.1f}</b>" if is_rate(metric) else f"<b>{den[c]:,.0f}</b>")
        hr.append(f"{c}: {_dengue_lbl(metric)} = {tr[-1]}")
        for k in keys:
            lab, u, _, worse_hi, _ = CONDITIONS[k]
            col = CITY_COND[k]
            v = float(col[c])
            sc = (v - col.min()) / (np.ptp(col.values) or 1)
            zr.append(sc if worse_hi else 1 - sc)
            tr.append(_fmt_cond(k, v))
            rank = int(col.rank(ascending=worse_hi)[c])  # 3 = worst
            hr.append(f"{c} — {lab}: {_fmt_cond(k, v)} ({u})<br>"
                      + ("worst" if rank == 3 else "best" if rank == 1 else "middle") + " of the 3 cities")
        z.append(zr); txt.append(tr); hov.append(hr)
    ylab = [f"{c}{'  ◀' if c in _sel(view_mode) else ''}" for c in order]
    xlab = ["Dengue<br><span style='font-size:10px'>" + ("per 100k/mo" if is_rate(metric) else "cases") + "</span>"] + \
           [f"{CONDITIONS[k][0]}<br><span style='font-size:10px'>{CONDITIONS[k][1]}</span>" for k in keys]
    fig = go.Figure(go.Heatmap(z=z, x=xlab, y=ylab, text=txt, texttemplate="%{text}", customdata=hov,
                               hovertemplate="%{customdata}<extra></extra>", zmin=0, zmax=1, showscale=False,
                               colorscale=SCALE_CARD, xgap=3, ygap=3,
                               textfont=dict(size=12, color=AXIS)))
    _base_layout(fig, 330)
    fig.update_layout(margin=dict(t=10, l=10, r=10, b=10))
    fig.update_xaxes(side="top", tickfont=dict(size=10.5))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=12))
    top = order[0]
    worst = [CONDITIONS[k][0].lower() for k in keys
             if int(CITY_COND[k].rank(ascending=CONDITIONS[k][3])[top]) == 3]
    if worst:
        note = [html.B(f"{top}, the city with the most dengue, is worst of the three on {len(worst)} of {len(keys)} "
                       "conditions: "), ", ".join(worst) + "."]
    else:
        note = [html.B(f"{top} has the most dengue but isn't worst on any condition"),
                (" — with Total cases, bigger cities simply have more cases. Switch the header Metric to Rate / 100k "
                 "to compare fairly." if not is_rate(metric) else ".")]
    return fig


def sanitation_figure(metric, m0, m1, view_mode):
    den, order = _order(metric, m0, m1)
    sel = _sel(view_mode)
    fig = go.Figure()
    for c in order:
        lbl = f"{c} (dengue {den[c]:,.1f})" if is_rate(metric) else f"{c} (dengue {den[c]:,.0f})"
        ys = [CITY_COND.at[c, k] for k, _ in SANIT_TYPES]
        fig.add_bar(x=[t for _, t in SANIT_TYPES], y=ys, name=lbl, marker_color=CITY_COLORS[c],
                    opacity=CITY_ALPHA(c, sel), text=[f"{y:.1f}" for y in ys], textposition="outside",
                    cliponaxis=False, hovertemplate=c + "<br>%{x}: %{y:.1f} per 100k people<extra></extra>")
    _base_layout(fig, 330, barmode="group")
    fig.update_layout(margin=dict(t=50), bargap=0.25, legend=dict(title=None, font=dict(size=11)))
    fig.update_yaxes(title="Mapped points per 100k people", rangemode="tozero")
    top = order[0]
    tw = {c: CITY_COND.at[c, "n_toilet"] + CITY_COND.at[c, "n_water"] for c in order}
    low = min(tw, key=tw.get)
    note = [html.B(f"{low} has the fewest mapped toilets and water points: {tw[low]:.1f} per 100k people "
                   f"(vs {max(tw.values()):.1f} in {max(tw, key=tw.get)}). ")]
    if low == top:
        note.append("It is also the city with the most dengue — less reliable water supply often means more stored "
                    "water in drums and pails, where mosquitoes breed.")
    else:
        note.append(f"{top} has the most dengue, so mapped facilities alone don't explain it.")
    wmax = CITY_COND["n_waste"].idxmax()
    note.append(f" {wmax} has the most mapped waste & recycling points ({CITY_COND.at[wmax, 'n_waste']:.1f}) — "
                "these may mark collection sites, not cleaner streets.")
    return fig


def flood_figure(metric, m0, m1, view_mode):
    den, order = _order(metric, m0, m1)
    sel = _sel(view_mode)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, shared_yaxes=True,
                        subplot_titles=("Big storm (25-year flood)", "Common storm (5-year flood)"))
    for i, (sfx, key) in enumerate((("25yr", "flood25_medhigh"), ("5yr", "flood5_medhigh")), start=1):
        for lvl, col, nm in (("high", FLOOD_HIGH, "High hazard"), ("med", FLOOD_MED, "Medium hazard")):
            colname = f"pct_area_flood_hazard_{sfx}_{lvl}"
            ys = [float(np.average(STATIC.loc[STATIC["City"] == c, colname].fillna(0),
                                   weights=STATIC.loc[STATIC["City"] == c, "pop_count_total"].fillna(0))) for c in order]
            fig.add_bar(x=order, y=ys, name=nm, marker_color=col, legendgroup=nm, showlegend=(i == 1),
                        marker_opacity=[CITY_ALPHA(c, sel) for c in order],
                        hovertemplate="%{x}: %{y:.1f}% of land at " + nm.lower() + "<extra></extra>", row=1, col=i)
        tot = [CITY_COND.at[c, key] for c in order]
        fig.add_scatter(x=order, y=tot, mode="text", text=[f"{t:.0f}%" for t in tot], textposition="top center",
                        showlegend=False, hoverinfo="skip", row=1, col=i)
    _base_layout(fig, 330, barmode="stack")
    fig.update_layout(margin=dict(t=60), legend=dict(y=1.16))
    fig.update_yaxes(rangemode="tozero", range=[0, float(CITY_COND["flood25_medhigh"].max()) * 1.25], row=1, col=1)
    fig.update_yaxes(title_text="% of land at medium/high flood hazard", row=1, col=1)
    fig.update_annotations(font=dict(size=12, color=MUTED))
    fl = CITY_COND["flood25_medhigh"]
    fmax = fl.idxmax()
    note = [html.B(f"{fmax} has the most flood-prone land: {fl[fmax]:.0f}% of its area"),
            f" (vs {fl.min():.0f}% in {fl.idxmin()}). "]
    note.append("It is also the city with the most dengue — flood water left in yards, gutters and containers can "
                "become breeding sites." if fmax == order[0] else f"{order[0]} has the most dengue.")
    f5 = CITY_COND["flood5_medhigh"]
    note.append(f" Even in a common storm, {f5[fmax]:.0f}% of {fmax} floods.")
    return fig


def crowd_figure(metric, m0, m1, view_mode):
    den, order = _order(metric, m0, m1)
    sel = _sel(view_mode)
    panels = [("pop_density", "People per km²"), ("google_bldgs_pct_built_up_area", "Built-up land (%)"),
              ("pct_not_15min", "People >15 min from a health centre (%)")]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09, subplot_titles=[t for _, t in panels])
    for i, (k, t) in enumerate(panels, start=1):
        ys = [CITY_COND.at[c, k] for c in order]
        fig.add_bar(x=order, y=ys, marker_color=[CITY_COLORS[c] for c in order],
                    marker_opacity=[CITY_ALPHA(c, sel) for c in order], showlegend=False,
                    text=[_fmt_cond(k, v) for v in ys], textposition="outside", cliponaxis=False,
                    hovertemplate="%{x}: %{text}<extra>" + t + "</extra>", row=1, col=i)
        fig.update_yaxes(rangemode="tozero", range=[0, max(ys) * 1.25], showticklabels=False, row=1, col=i)
    _base_layout(fig, 330)
    fig.update_layout(margin=dict(t=50))
    fig.update_xaxes(tickfont=dict(size=10))
    fig.update_annotations(font=dict(size=11, color=MUTED))
    d = CITY_COND["pop_density"]; h = CITY_COND["pct_not_15min"]
    top = order[0]
    note = [html.B(f"{d.idxmax()} is the most crowded ({d.max():,.0f} people per km²); "
                   f"{h.idxmax()} has the most people far from a health centre ({h.max():.0f}% more than 15 min away). "),
            (f"{top}, the highest-dengue city, is also crowded and has the weakest health access, so early "
             "detection and outreach matter most there." if h.idxmax() == top else
             f"{top} has the most dengue.")]
    return fig


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@callback(
    Output("j-year-dd", "options"),
    Output("j-chips", "children"),
    Input("time-range", "data"),
    Input("filter-city", "value"),
    Input("filter-metric", "value"),
)
def j_year_options(time_range, view_mode, metric):
    cities, years = cities_for(view_mode), years_in_range(time_range)
    fl = year_flags(cities, metric)["flags"]
    opts = [{"label": year_label(y, fl[y]), "value": y} for y in years]
    chips = [html.Button(year_label(y, fl[y]), id={"type": "j-chip", "year": y}, n_clicks=0,
                         className=f"j-chip j-chip-{fl[y]}") for y in years if fl[y]]
    return opts, chips or html.Span("no flagged years in this range", className="rule-muted")


_PICK_INPUTS = (([Input("j-heatmap", "clickData")] if INCLUDE_PLAN else [])
                + [Input({"type": "j-chip", "year": ALL}, "n_clicks"), Input("j-year-dd", "options"),
                   State("j-year-dd", "value")])


@callback(Output("j-year-dd", "value"), *_PICK_INPUTS)
def j_pick_year(*args):
    if INCLUDE_PLAN:
        heat_click, _chips, options, current = args
    else:
        _chips, options, current = args
        heat_click = None
    trig = ctx.triggered_id
    valid = [o["value"] for o in (options or [])]
    if trig == "j-heatmap" and heat_click:
        y = int(str(heat_click["points"][0]["y"])[:4])
        return y if y in valid else no_update
    if isinstance(trig, dict) and trig.get("type") == "j-chip":
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update
        return int(trig["year"])
    # options changed (time range / city / metric): keep the year if still valid, else pick a sensible one
    if current in valid:
        return no_update
    if not valid:
        return None
    labels = {o["value"]: o["label"] for o in options}
    spikes = [y for y in valid if "spike" in labels[y]]
    return spikes[-1] if spikes else valid[-1]


if INCLUDE_PLAN:  # View 4 callbacks are registered only when the section is in the layout
    @callback(
        Output("j-heatmap", "figure"),
        Output("j-calendar", "children"),
        Input("time-range", "data"),
        Input("filter-city", "value"),
        Input("filter-metric", "value"),
        Input("j-year-dd", "value"),
    )
    def j_plan(time_range, view_mode, metric, year):
        cities, years = cities_for(view_mode), years_in_range(time_range)
        cards = calendar_cards(cities, metric, years)
        return heatmap_figure(cities, metric, years, year), cards


@callback(
    Output("j-drill", "figure"),
    Input("j-year-dd", "value"),
    Input("filter-city", "value"),
    Input("filter-metric", "value"),
)
def j_drill(year, view_mode, metric):
    if year is None:
        return go.Figure()
    return drill_figure(cities_for(view_mode), metric, int(year))


@callback(
    Output("j-rain", "figure"),
    Output("j-wet", "figure"),
    Output("j-wx", "figure"),
    Output("j-yrs", "figure"),
    Input("time-range", "data"),
    Input("filter-city", "value"),
    Input("filter-metric", "value"),
)
def j_weather(time_range, view_mode, metric):
    cities = cities_for(view_mode)
    m0, m1 = months_in_range(time_range)
    return tuple(f(cities, metric, m0, m1) for f in (rain_figure, wet_figure, weather_year_figure, years_figure))


@callback(
    Output("j-map", "figure"),
    Input("time-range", "data"),
    Input("filter-city", "value"),
    Input("filter-metric", "value"),
    Input("j-map-layer", "value"),
    Input("j-map-month", "value"),
)
def j_map(time_range, view_mode, metric, layer, cal_month):
    m0, m1 = months_in_range(time_range)
    return map_figure(cities_for(view_mode), metric, m0, m1, layer or "pr", int(cal_month or 0))


@callback(
    Output("j-card", "figure"),
    Output("j-san", "figure"),
    Output("j-flood", "figure"),
    Output("j-crowd", "figure"),
    Input("time-range", "data"),
    Input("filter-city", "value"),
    Input("filter-metric", "value"),
)
def j_neighbourhood(time_range, view_mode, metric):
    m0, m1 = months_in_range(time_range)
    return tuple(f(metric, m0, m1, view_mode) for f in (report_card_figure, sanitation_figure, flood_figure, crowd_figure))



# ---------------------------------------------------------------------------
# User guide popup: shown on first load (unless "Don't show again" was ticked; saved in localStorage)
# ---------------------------------------------------------------------------
_GUIDE_ITEMS_ALL = [
    ("🧭 How to use it", "The page is arranged as views, top to bottom: View 1 Overview → View 2 Drill down → "
                        "View 3 Explain."),
    ("👥 Who it's for", "City Health Offices (CHO / CESU) and DOH surveillance staff in Mandaluyong, Muntinlupa and "
                       "Navotas, plus the City Environment and Natural Resources Office (CENRO) and City Engineering "
                       "for waste management and drainage declogging."),
    ("🔎 Header controls", "City / barangay, Time range and Metric (Rate / 100k vs Total cases) apply to every view. "
                          "Rates compare cities of different size; total cases size the workload. Quick time ranges "
                          "apply at once; after changing the city, click Apply filters."),
    ("① Overview", "KPI cards, Disease Burden (ranked diseases), Trend over time and the risk map (click a city for "
                   "barangay estimates). In Trend over time, switch Monthly trend (drag or scroll to zoom into months, "
                   "double-click to reset) or Seasonality (City/Year) — one group of bars per month, stacked by year. "
                   "▶ Play / ⏮ ⏭ step month by month."),
    ("② Drill down", "Pick a year with the dropdown or a Quick pick chip (★ = spike year, ▲ = above average). "
                     "Monthly bars are compared with the average of other years. Shaded months sit above the alert "
                     "threshold (average + 1 SD). There is no separate Detect view."),
    ("③ Explain", "Rainfall, climate and neighbourhood conditions next to dengue. Sanitation and the report card are "
                  "useful for CENRO (waste management); flooding and standing water for City Engineering (drainage "
                  "declogging). These are patterns that go together, not proof of cause."),
    ("④ Plan & act", "Year × month heatmap — click a row to open that year in View 2. The planning calendar marks "
                     "PEAK months and the PREPARE months before them (a planning heuristic, not an official guideline)."),
    ("🎨 Colours", "Cities are always Mandaluyong gold, Muntinlupa orange, Navotas dark red — left to right, in every "
                  "legend. Dengue is orange, with dark red for spikes and peaks. Rain, humidity, temperature and flood "
                  "hazard use blues (lighter = less, darker = more)."),
    ("❓ FAQ", "The FAQ button opens a longer Q&A on the views, colours, data and how each office can use the charts. "
             "Press ? Guide to see this tour again."),
]
# View 4 card only in the full view (--option all)
GUIDE_ITEMS = [it for it in _GUIDE_ITEMS_ALL if INCLUDE_PLAN or not it[0].startswith("④")]


def guide_modal():
    return html.Div(
        id="guide-modal",
        className="guide-overlay",
        style={"display": "none"},
        children=html.Div(
            className="guide-box",
            role="dialog",
            children=[
                html.Div(
                    className="guide-head",
                    children=[
                        html.H2("Welcome! How to use this dashboard"),
                        html.P("A short tour of the Metro Manila Dengue Dashboard."),
                    ],
                ),
                html.Div(
                    className="guide-list",
                    children=[
                        html.Div(className="guide-item", children=[html.H4(t), html.P(d)])
                        for t, d in GUIDE_ITEMS
                    ],
                ),
                html.Div(
                    className="guide-foot",
                    children=[
                        dcc.Checklist(id="guide-dont-show", options=[{"label": " Don't show this again", "value": "hide"}],
                                      value=[], className="guide-check"),
                        html.Button("Got it", id="guide-close", n_clicks=0, className="anim-btn anim-btn-primary"),
                    ],
                ),
            ],
        ),
    )


app.layout = html.Div(
    className="app-shell",
    children=[
        dcc.Store(id="guide-seen", storage_type="local"),   # True once "Don't show again" was ticked
        guide_modal(),
        html.Main(
            className="main-col",
            children=[
                html.Div(
                    className="dashboard-header dashboard-header-flex",
                    children=[
                        html.Div(className="header-title", children=[
                            html.H1("Metro Manila Dengue Dashboard"),
                            html.P("(Project CCHAIN - Mandaluyong, Muntinlupa, Navotas) | Jan 2008 - Dec 2022"),
                        ]),
                        # Filter bar (moved from the old left sidebar): same ids/callbacks as before
                        html.Div(
                            className="header-filters",
                            children=[
                                html.Div(
                                    className="hf-item hf-city",
                                    children=[
                                        html.Label("Cities / Barangays", className="filter-label hf-label"),
                                        dcc.Dropdown(
                                            id="filter-city",
                                            options=LOCATION_OPTIONS,
                                            value=VIEW_ALL_CITIES,
                                            clearable=False,
                                            className="filter-dropdown",
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="hf-item hf-time",
                                    children=[
                                        html.Label("Time range", className="filter-label hf-label"),
                                        dcc.Store(id="time-range", data=DEFAULT_RANGE),
                                        html.Div(
                                            className="tr-picker",
                                            children=[
                                                # The button shows the current range; clicking it opens the panel
                                                html.Button(
                                                    id="tr-button",
                                                    className="tr-button",
                                                    n_clicks=0,
                                                    children=[
                                                        html.Span("🗓", className="tr-icon"),
                                                        html.Span(
                                                            className="tr-button-text",
                                                            children=[
                                                                html.Span(DEFAULT_RANGE["label"], id="tr-button-label", className="tr-button-label"),
                                                                html.Span(_range_text(DEFAULT_RANGE), id="tr-button-range", className="tr-button-range"),
                                                            ],
                                                        ),
                                                        html.Span("▾", className="tr-caret"),
                                                    ],
                                                ),
                                                html.Div(
                                                    id="tr-panel",
                                                    className="tr-panel",
                                                    style={"display": "none"},
                                                    children=[
                                                        html.Div(
                                                            className="tr-col tr-col-quick",
                                                            children=[
                                                                html.Div("Quick ranges", className="tr-section-title"),
                                                                html.Div(
                                                                    className="tr-quick-list",
                                                                    children=[
                                                                        html.Button(
                                                                            label,
                                                                            id={"type": "tr-preset", "key": key},
                                                                            n_clicks=0,
                                                                            className="tr-quick-btn",
                                                                        )
                                                                        for key, (label, _, _) in QUICK_RANGES.items()
                                                                    ],
                                                                ),
                                                                html.Div("Single year", className="tr-section-title"),
                                                                html.Div(
                                                                    className="tr-year-grid",
                                                                    children=[
                                                                        html.Button(
                                                                            str(yr),
                                                                            id={"type": "tr-preset", "key": f"y{yr}"},
                                                                            n_clicks=0,
                                                                            className="tr-year-btn",
                                                                        )
                                                                        for yr in YEARS
                                                                    ],
                                                                ),
                                                            ],
                                                        ),
                                                        html.Div(
                                                            className="tr-col tr-col-custom",
                                                            children=[
                                                                html.Div("Custom range", className="tr-section-title"),
                                                                html.Label("Start month", className="tr-field-label"),
                                                                html.Div(
                                                                    className="tr-month-row",
                                                                    children=[
                                                                        dcc.Dropdown(id="tr-start-month", options=MONTH_NAME_OPTIONS, value=1, clearable=False, searchable=False, className="tr-dropdown tr-dd-month"),
                                                                        dcc.Dropdown(id="tr-start-year", options=YEAR_OPTIONS, value=YEARS[0], clearable=False, searchable=False, className="tr-dropdown tr-dd-year"),
                                                                    ],
                                                                ),
                                                                html.Label("End month", className="tr-field-label"),
                                                                html.Div(
                                                                    className="tr-month-row",
                                                                    children=[
                                                                        dcc.Dropdown(id="tr-end-month", options=MONTH_NAME_OPTIONS, value=12, clearable=False, searchable=False, className="tr-dropdown tr-dd-month"),
                                                                        dcc.Dropdown(id="tr-end-year", options=YEAR_OPTIONS, value=YEARS[-1], clearable=False, searchable=False, className="tr-dropdown tr-dd-year"),
                                                                    ],
                                                                ),
                                                                html.Label("Or drag the slider", className="tr-field-label"),
                                                                html.Div(
                                                                    className="tr-slider-wrap",
                                                                    children=[
                                                                        dcc.RangeSlider(
                                                                            id="tr-slider",
                                                                            min=0,
                                                                            max=len(ALL_MONTHS) - 1,
                                                                            step=1,
                                                                            value=[0, len(ALL_MONTHS) - 1],
                                                                            marks=SLIDER_MARKS,
                                                                            allow_direct_input=False,  # hide the raw 0..179 number boxes
                                                                            allowCross=False,
                                                                            className="tr-slider",
                                                                        ),
                                                                        html.Div(
                                                                            className="tr-slider-values",
                                                                            children=[
                                                                                html.Span(MONTH_MIN, id="tr-slider-start", className="tr-slider-chip"),
                                                                                html.Span("→", className="tr-slider-arrow"),
                                                                                html.Span(MONTH_MAX, id="tr-slider-end", className="tr-slider-chip"),
                                                                            ],
                                                                        ),
                                                                    ],
                                                                ),
                                                                html.Div(f"Data available: {MONTH_MIN} → {MONTH_MAX}", className="tr-hint"),
                                                                html.Div("", id="tr-error", className="tr-error"),
                                                                html.Div(
                                                                    className="tr-actions",
                                                                    children=[
                                                                        html.Button("Cancel", id="tr-cancel", n_clicks=0, className="tr-btn-secondary"),
                                                                        html.Button("Apply", id="tr-apply", n_clicks=0, className="tr-btn-primary"),
                                                                    ],
                                                                ),
                                                            ],
                                                        ),
                                                    ],
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="hf-item hf-metric",
                                    children=[
                                        html.Label("Metric (all steps)", className="filter-label hf-label"),
                                        dcc.RadioItems(
                                            id="filter-metric",
                                            options=[
                                                {"label": "Rate / 100k", "value": METRIC_RATE},
                                                {"label": "Total cases", "value": METRIC_TOTAL},
                                            ],
                                            value=METRIC_RATE,
                                            inline=True,
                                            className="metric-radios hf-radios",
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="hf-item hf-btn",
                                    children=[
                                        html.Button(
                                            "Apply filters",
                                            id="apply-filters",
                                            n_clicks=0,
                                            className="apply-btn hf-apply",
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="header-btns",
                            children=[
                                html.Button("? Guide", id="guide-open", n_clicks=0, className="faq-open-btn",
                                            title="How to use this dashboard"),
                                html.Button("❓ FAQ", id="faq-open", n_clicks=0, className="faq-open-btn",
                                            title="Frequently Asked Questions"),
                            ],
                        ),
                    ],
                ),
                intro_banner(),
                html.Div(
                    id="step1-head",
                    className="step-section step1-section",
                    children=step_header(1, "Overview", "What does the dengue situation look like?"),
                ),
                # Play / Pause animation bar: steps month by month through the applied time range
                dcc.Store(id="anim-frame", data=None),      # None = normal (full range) view
                dcc.Store(id="anim-playing", data=False),
                dcc.Interval(id="anim-interval", interval=ANIM_SPEEDS[1.0], disabled=True, n_intervals=0),
                html.Div(
                    id="anim-bar",
                    className="anim-bar",
                    children=[
                        html.Div(
                            className="anim-buttons",
                            children=[
                                html.Button("⏮ Back one month", id="anim-step-back", n_clicks=0, className="anim-btn", title="Go back one month (pauses playback)"),
                                html.Button("▶ Play", id="anim-play", n_clicks=0, className="anim-btn anim-btn-primary"),
                                html.Button("Forward one month ⏭", id="anim-step-fwd", n_clicks=0, className="anim-btn", title="Go forward one month (pauses playback)"),
                                html.Button("↺ Replay", id="anim-replay", n_clicks=0, className="anim-btn", title="Start again from the first month"),
                                html.Button("⏹ Full view", id="anim-reset", n_clicks=0, className="anim-btn", title="Stop and show the whole range"),
                            ],
                        ),
                        html.Div(
                            className="anim-speed",
                            children=[
                                html.Span("Speed", className="anim-speed-label"),
                                dcc.RadioItems(
                                    id="anim-speed",
                                    options=[{"label": f"{s:g}x", "value": s} for s in ANIM_SPEEDS],
                                    value=1.0,
                                    inline=True,
                                    className="anim-speed-radios",
                                ),
                            ],
                        ),
                        html.Div(
                            className="anim-status",
                            children=[
                                html.Div(_anim_label(None, DEFAULT_RANGE, False), id="anim-label", className="anim-label"),
                                html.Div(className="anim-progress", children=html.Div(id="anim-progress-fill", className="anim-progress-fill", style={"width": "100%"})),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    id="overview-card",
                    className="overview-card",
                    children=[
                        html.H2("Overview", className="overview-title"),
                        html.Div(
                            className="kpi-row",
                            children=[
                                kpi_card("Total dengue cases", "kpi-total", _default_kpis["total_cases"]),
                                kpi_card("Avg. monthly rate / 100k", "kpi-rate", _default_kpis["avg_rate"]),
                                kpi_card("Highest-rate city", "kpi-city", _default_kpis["highest_city"]),
                                kpi_card("Peak outbreak month", "kpi-month", _default_kpis["peak_month"]),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    id="viz-grid",
                    className="viz-grid",
                    children=[
                        html.Div(
                            className="viz-left",
                            children=[
                                html.Div(
                                    className="viz-card",
                                    children=[
                                        html.H3("Disease Burden", className="viz-title"),
                                        dcc.RadioItems(
                                            id="q1-mode",
                                            options=[
                                                {"label": "This month (latest trend)", "value": Q1_MODE_MONTH},
                                                {"label": "Cumulative (running total)", "value": Q1_MODE_CUMULATIVE},
                                            ],
                                            value=Q1_MODE_MONTH,
                                            inline=True,
                                            className="metric-radios",
                                        ),
                                        dcc.Graph(id="q1-chart", figure=build_q1_figure(), config={"displayModeBar": False}),
                                    ],
                                ),
                                html.Div(
                                    className="viz-card",
                                    children=[
                                        html.H3("Trend over time", className="viz-title"),
                                        html.P("When do outbreaks peak?", className="viz-subtitle"),
                                        dcc.RadioItems(
                                            id="trend-view",
                                            options=[
                                                {"label": "Monthly trend", "value": TREND_MONTHLY},
                                                {"label": "Seasonality (City/Year)", "value": TREND_SEASON},
                                            ],
                                            value=TREND_MONTHLY,
                                            inline=True,
                                            className="metric-radios trend-radios",
                                        ),
                                        dcc.Graph(id="q3-chart", figure=build_q3_figure(),
                                                  config={"scrollZoom": True, "displaylogo": False,
                                                          "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"]},
                                                  style={"width": "100%", "height": "480px"}, className="trend-graph"),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            className="viz-right",
                            children=[
                                html.Div(
                                    className="viz-card viz-card-tall",
                                    children=[
                                        html.H3("Geographic risk", className="viz-title"),
                                        html.P("Where is the burden highest?", className="viz-subtitle"),
                                        dcc.Graph(
                                            id="q2-map",
                                            figure=build_q2_map(METRIC_RATE, VIEW_ALL_CITIES, MONTH_MIN, MONTH_MAX),
                                            config={"displayModeBar": True},
                                            className="map-graph",
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
                journey_sections(),
                # FAQ page (hidden until the FAQ button in the header is clicked)
                html.Div(
                    id="faq-view",
                    className="faq-view",
                    style={"display": "none"},
                    children=html.Div(
                        className="faq-page",
                        children=[
                            html.Button("← Back to dashboard", id="faq-back", n_clicks=0, className="faq-back"),
                            html.H1("Frequently Asked Questions", className="faq-page-title"),
                            html.Div(render_faq(), className="faq-list"),
                        ],
                    ),
                ),
                # References: compact footer (moved from the old left sidebar)
                html.Div(
                    id="refs-footer",
                    className="refs-footer",
                    children=[
                        html.Div("References", className="refs-header refs-footer-title"),
                        html.Ol(
                            className="refs-list refs-footer-list",
                            children=[
                                html.Li(html.A(label, href=url, target="_blank", rel="noopener noreferrer"))
                                for label, url in REFERENCE_LINKS
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ],
)


@callback(
    Output("anim-bar", "style"),
    Output("overview-card", "style"),
    Output("viz-grid", "style"),
    Output("journey-intro", "style"),
    Output("step1-head", "style"),
    Output("journey-steps", "style"),
    Output("faq-view", "style"),
    Output("faq-open", "children"),
    Input("faq-open", "n_clicks"),
    Input("faq-back", "n_clicks"),
    State("faq-view", "style"),
    prevent_initial_call=True,
)
def toggle_faq(_open, _back, faq_style):
    """FAQ button switches between the dashboard and the FAQ page (the button also works as a toggle)."""
    hide, show = {"display": "none"}, {}
    faq_open = (faq_style or {}).get("display") != "none"
    if ctx.triggered_id == "faq-back" or faq_open:
        return show, show, show, show, show, show, hide, "❓ FAQ"
    return hide, hide, hide, hide, hide, hide, {"display": "block"}, "📊 Dashboard"


@callback(
    Output("guide-modal", "style"),
    Output("guide-seen", "data"),
    Input("guide-open", "n_clicks"),
    Input("guide-close", "n_clicks"),
    State("guide-dont-show", "value"),
    State("guide-seen", "data"),
)
def toggle_guide(_open, _close, dont_show, seen):
    """Show the guide on first load (unless dismissed for good), reopen with ? Guide, close with Got it."""
    shown, hidden = {"display": "flex"}, {"display": "none"}
    trig = ctx.triggered_id
    if trig == "guide-open":
        return shown, no_update
    if trig == "guide-close":
        return hidden, ("hide" in (dont_show or [])) or bool(seen)
    return (hidden if seen else shown), no_update


@callback(
    Output("time-range", "data"),
    Output("tr-panel", "style"),
    Output("tr-error", "children"),
    Output("tr-start-month", "value"),
    Output("tr-start-year", "value"),
    Output("tr-end-month", "value"),
    Output("tr-end-year", "value"),
    Output("tr-slider", "value"),
    Input("tr-button", "n_clicks"),
    Input({"type": "tr-preset", "key": ALL}, "n_clicks"),
    Input("tr-apply", "n_clicks"),
    Input("tr-cancel", "n_clicks"),
    Input("tr-start-month", "value"),
    Input("tr-start-year", "value"),
    Input("tr-end-month", "value"),
    Input("tr-end-year", "value"),
    Input("tr-slider", "value"),
    State("time-range", "data"),
    State("tr-panel", "style"),
    prevent_initial_call=True,
)
def time_range_picker(_open, _presets, _apply, _cancel, s_month, s_year, e_month, e_year, slider, current, panel_style):
    """
    One callback for the whole time range panel (so there are no circular-callback errors):
      - open / close / cancel the panel
      - quick ranges and single years (applied right away)
      - keeps the custom dropdowns and the slider in sync (two-way)
      - Apply commits the custom range (start must be on or before end)
    Output order: (store, panel style, error, start month, start year, end month, end year, slider)
    """
    hidden, shown = {"display": "none"}, {"display": "flex"}
    trig = ctx.triggered_id
    current = current or DEFAULT_RANGE
    nothing = (no_update,) * 8

    def custom(m0: str, m1: str) -> tuple:
        """Values for the custom section: (start month, start year, end month, end year, slider)."""
        (y0, mo0), (y1, mo1) = _split(m0), _split(m1)
        return mo0, y0, mo1, y1, [_to_index(m0), _to_index(m1)]

    # Toggle the panel; when opening, show the currently applied range in the dropdowns AND slider
    if trig == "tr-button":
        if (panel_style or {}).get("display") == "flex":
            return (no_update, hidden, "") + (no_update,) * 5
        return (no_update, shown, "") + custom(current["start"], current["end"])

    # Cancel: close and put the dropdowns + slider back to the applied range
    if trig == "tr-cancel":
        return (no_update, hidden, "") + custom(current["start"], current["end"])

    # A quick range or single-year button was clicked: apply it right away
    if isinstance(trig, dict) and trig.get("type") == "tr-preset":
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return nothing
        key = trig["key"]
        if key in QUICK_RANGES:
            label, m0, m1 = QUICK_RANGES[key]
        else:
            yr = key[1:]
            label, m0, m1 = f"Year {yr}", f"{yr}-01", f"{yr}-12"
        return ({"start": m0, "end": m1, "label": label}, hidden, "") + custom(m0, m1)

    # Slider moved -> update the four dropdowns
    if trig == "tr-slider" and slider:
        m0, m1 = ALL_MONTHS[min(slider)], ALL_MONTHS[max(slider)]
        return (no_update, no_update, "") + custom(m0, m1)[:4] + (no_update,)

    # A dropdown changed -> move the slider (only if the range is valid)
    if trig in ("tr-start-month", "tr-start-year", "tr-end-month", "tr-end-year"):
        start, end = _join(s_year, s_month), _join(e_year, e_month)
        if not start or not end:
            return nothing
        if start > end:
            return (no_update, no_update, "Start month must be on or before the end month.") + (no_update,) * 5
        return (no_update, no_update, "") + (no_update,) * 4 + ([_to_index(start), _to_index(end)],)

    # Custom range: validate start <= end, then commit
    if trig == "tr-apply":
        start, end = _join(s_year, s_month), _join(e_year, e_month)
        if not start or not end:
            return (no_update, shown, "Please pick both a start and an end month.") + (no_update,) * 5
        if start > end:
            return (no_update, shown, "Start month must be on or before the end month.") + (no_update,) * 5
        return ({"start": start, "end": end, "label": "Custom range"}, hidden, "") + (no_update,) * 5

    return nothing


@callback(
    Output("tr-slider-start", "children"),
    Output("tr-slider-end", "children"),
    Input("tr-slider", "drag_value"),
    Input("tr-slider", "value"),
)
def show_slider_months(drag_value, value):
    """Live 'YYYY-MM → YYYY-MM' label under the slider (updates while dragging)."""
    v = drag_value or value or [0, len(ALL_MONTHS) - 1]
    return ALL_MONTHS[min(v)], ALL_MONTHS[max(v)]


@callback(
    Output("tr-button-label", "children"),
    Output("tr-button-range", "children"),
    Input("time-range", "data"),
)
def show_time_range(time_range):
    time_range = time_range or DEFAULT_RANGE
    return time_range["label"], _range_text(time_range)


@callback(
    Output("anim-frame", "data"),
    Output("anim-playing", "data"),
    Output("anim-interval", "disabled"),
    Output("anim-play", "children"),
    Input("anim-play", "n_clicks"),
    Input("anim-replay", "n_clicks"),
    Input("anim-reset", "n_clicks"),
    Input("anim-step-back", "n_clicks"),
    Input("anim-step-fwd", "n_clicks"),
    Input("anim-interval", "n_intervals"),
    Input("time-range", "data"),
    State("anim-frame", "data"),
    State("anim-playing", "data"),
    prevent_initial_call=True,
)
def animation_control(_play, _replay, _reset, _back, _fwd, _tick, time_range, frame, playing):
    """
    Play / Pause / Replay / Full view.  Output: (frame, playing, interval disabled, play button text)
      frame = index of the last month shown (0 = first month of the applied range); None = full view.
    """
    trig = ctx.triggered_id
    n = len(_range_months(time_range))
    stopped = (None, False, True, "▶ Play")

    # A new time range (or Full view) resets the animation to the normal view
    if trig in ("time-range", "anim-reset") or n <= 1:
        return stopped
    if trig == "anim-replay":
        return 0, True, False, "⏸ Pause"
    if trig in ("anim-step-back", "anim-step-fwd"):
        # Move one month back/forward (clamped to the applied range) and pause playback.
        # From the full view (frame None) the current month is the last one.
        cur = n - 1 if frame is None else int(frame)
        nxt = cur - 1 if trig == "anim-step-back" else cur + 1
        nxt = max(0, min(n - 1, nxt))
        return nxt, False, True, "▶ Play"
    if trig == "anim-play":
        if playing:  # Pause: keep the partial state on screen
            return no_update, False, True, "▶ Play"
        start = 0 if frame is None or frame >= n - 1 else int(frame)
        return start, True, False, "⏸ Pause"
    if trig == "anim-interval":
        if not playing:
            return no_update, no_update, True, no_update
        nxt = 0 if frame is None else int(frame) + 1
        if nxt >= n - 1:  # reached the last month -> stop at the normal full-range view
            return stopped
        return nxt, no_update, no_update, no_update
    return (no_update,) * 4


@callback(
    Output("anim-interval", "interval"),
    Input("anim-speed", "value"),
)
def set_anim_speed(speed):
    return ANIM_SPEEDS.get(speed, ANIM_SPEEDS[1.0])


@callback(
    Output("anim-label", "children"),
    Output("anim-progress-fill", "style"),
    Input("anim-frame", "data"),
    Input("anim-playing", "data"),
    Input("time-range", "data"),
)
def show_anim_status(frame, playing, time_range):
    n = max(len(_range_months(time_range)), 1)
    pct = 100 if frame is None else round((int(frame) + 1) / n * 100, 1)
    return _anim_label(frame, time_range, playing), {"width": f"{pct}%"}

@callback(
    Output("kpi-total", "children"),
    Output("kpi-rate", "children"),
    Output("kpi-city", "children"),
    Output("kpi-month", "children"),
    Output("q1-chart", "figure"),
    Output("q2-map", "figure"),
    Output("q3-chart", "figure"),
    Output("filter-city", "value"),
    Input("apply-filters", "n_clicks"),
    Input("q2-map", "clickData"),
    Input("trend-view", "value"),
    Input("time-range", "data"),
    Input("anim-frame", "data"),
    Input("q1-mode", "value"),
    State("filter-city", "value"),
    Input("filter-metric", "value"),      # global metric toggle: updates View 1 right away
    State("anim-speed", "value"),
    prevent_initial_call=False,
)
def apply_filters(n_clicks, map_click, trend_view, time_range, anim_frame, q1_mode, view_mode, metric, speed):
    view_mode = view_mode or VIEW_ALL_CITIES
    metric = metric or METRIC_RATE
    m0, m1 = _months_from_range(time_range)

    # Play animation: show data only up to the current animated month (cumulative)
    months = _range_months(time_range)
    anim_end = None
    if anim_frame is not None and months and int(anim_frame) < len(months) - 1:
        anim_end = months[int(anim_frame)]
    animating = ctx.triggered_id == "anim-frame"
    # Smooth Plotly transition, a bit shorter than the time between frames
    # (only between animation frames: the first frame and the final full view are drawn normally,
    #  so titles and markers are fully refreshed there)
    transition_ms = None
    if animating and anim_end is not None and int(anim_frame) > 0:
        transition_ms = int(min(450, ANIM_SPEEDS.get(speed, 400) * 0.85))

    # Clicking a city or barangay on the map drills down to that city's barangay heatmap
    if ctx.triggered_id == "q2-map" and map_click:
        pt = map_click["points"][0]
        clicked_city = None
        loc = pt.get("location")
        if loc in ("Navotas", "Mandaluyong", "Muntinlupa"):
            clicked_city = loc
        else:
            custom = pt.get("customdata")
            if custom and len(custom) > 0 and custom[0] in ("Navotas", "Mandaluyong", "Muntinlupa"):
                clicked_city = custom[0]
        if clicked_city:
            view_mode = VIEW_ALL_CITIES if view_mode == clicked_city else clicked_city

    kpis = compute_kpis(view_mode, m0, anim_end or m1)
    q1_fig = build_q1_figure(
        view_mode=view_mode, month_start=m0, month_end=m1, anim_end=anim_end,
        transition_ms=transition_ms, mode=q1_mode or Q1_MODE_MONTH,
    )
    q3_fig = build_q3_figure(
        view_mode=view_mode, month_start=m0, month_end=m1, trend_view=trend_view,
        anim_end=anim_end, transition_ms=transition_ms, metric=metric,
    )
    # The map is NOT animated (re-sending the barangay shapes every frame would be slow);
    # it keeps showing the whole applied range.
    if animating:
        map_fig, view_out = no_update, no_update
    else:
        map_fig = build_q2_map(metric, view_mode, month_start=m0, month_end=m1)
        view_out = view_mode

    return (
        kpis["total_cases"],
        kpis["avg_rate"],
        kpis["highest_city"],
        kpis["peak_month"],
        q1_fig,
        map_fig,
        q3_fig,
        view_out,
    )


if __name__ == "__main__":
    print(f"Dashboard view: {OPTION} ({'Views 1-4' if INCLUDE_PLAN else 'Views 1-3, View 4 hidden'}) "
          f"on http://127.0.0.1:{PORT}")
    app.run(debug=True, port=PORT)
