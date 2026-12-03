"""Single shared colour palette for every chart in the dashboard.

City identity, dengue, and weather each have one family. Red/orange/gold always
mean dengue or a city; blue always means weather (rain, humidity, temperature,
flood, SPI). UI chrome (DLSU green) is separate and is not used as a data colour.
"""

# ---------------------------------------------------------------------------
# Named tokens
# ---------------------------------------------------------------------------
COLORS = {
    # Cities (and the dengue warm family they belong to)
    "navotas": "#9B1B1B",       # dark red
    "muntinlupa": "#F07020",    # orange
    "mandaluyong": "#E6B000",   # gold
    # Dengue when not split by city
    "dengue": "#F07020",
    "dengue_dark": "#9B1B1B",   # spikes, peaks, threshold, highlights
    "dengue_light": "#F5B27A",  # non-spike dengue years
    "dengue_soft": "rgba(155, 27, 27, 0.12)",
    "dengue_soft_fill": "#F3D0C8",
    # Weather (one blue family: lighter = less, darker = more)
    "rain": "#1D4ED8",
    "rain_dark": "#1E3A8A",
    "rain_mid": "#3B82F6",
    "rain_light": "#93C5FD",
    "rain_pale": "#BFDBFE",
    "humidity": "#2563EB",
    "temp": "#1E3A8A",          # slate/blue — never red
    # Flood hazard (same blues)
    "flood_high": "#1E3A8A",
    "flood_med": "#60A5FA",
    # Neutrals (axes, text, grid)
    "ink": "#111827",
    "axis": "#1e293b",
    "muted": "#334155",
    "grid": "#eef2f7",
    "watermark": "#94a3b8",
    # Rank movement on the disease-burden bars
    "rank_up": "#9B1B1B",
    "rank_down": "#5F7A4A",     # muted sage, not saturated green
    "rank_flat": "#475569",
    # UI chrome only (headers, selected-year outline) — not a data colour
    "dlsu_green": "#00703C",
}

# ---------------------------------------------------------------------------
# City identity — same hues and the same order on every chart
# Left-to-right bars and legends match Seasonality: Mandaluyong, Muntinlupa, Navotas
# ---------------------------------------------------------------------------
CITY_ORDER = ["Mandaluyong", "Muntinlupa", "Navotas"]
CITY_COLORS = {
    "Mandaluyong": COLORS["mandaluyong"],
    "Muntinlupa": COLORS["muntinlupa"],
    "Navotas": COLORS["navotas"],
}

# Short aliases used at call sites
DENGUE = COLORS["dengue"]
DENGUE_DARK = COLORS["dengue_dark"]
DENGUE_LIGHT = COLORS["dengue_light"]
DENGUE_SOFT = COLORS["dengue_soft"]
DENGUE_SOFT_FILL = COLORS["dengue_soft_fill"]
RAIN = COLORS["rain"]
RAIN_DARK = COLORS["rain_dark"]
RAIN_MID = COLORS["rain_mid"]
RAIN_LIGHT = COLORS["rain_light"]
RAIN_PALE = COLORS["rain_pale"]
HUMIDITY = COLORS["humidity"]
TEMP = COLORS["temp"]
FLOOD_HIGH = COLORS["flood_high"]
FLOOD_MED = COLORS["flood_med"]
INK = COLORS["ink"]
GRID = COLORS["grid"]
MUTED = COLORS["muted"]
AXIS = COLORS["axis"]
WATERMARK = COLORS["watermark"]
RANK_UP = COLORS["rank_up"]
RANK_DOWN = COLORS["rank_down"]
RANK_FLAT = COLORS["rank_flat"]
GREEN = DLSU_GREEN = COLORS["dlsu_green"]

# Wet / dry rainfall groups (lighter = less rain, darker = more)
WET_DRY = [RAIN_PALE, RAIN_MID, RAIN_DARK]

# ---------------------------------------------------------------------------
# Continuous scales (dengue = warm, rain / SPI = blue)
# ---------------------------------------------------------------------------
SCALE_DENGUE = [
    [0.00, "#FFF6E0"],
    [0.25, "#F0C14A"],
    [0.55, "#F07020"],
    [0.80, "#C44818"],
    [1.00, "#9B1B1B"],
]
SCALE_RAIN = [
    [0.00, "#DBEAFE"],
    [0.50, "#3B82F6"],
    [1.00, "#1E3A8A"],
]
# SPI-3: dry (negative) = sand/gold, wet (positive) = dark blue
SCALE_SPI = [
    [0.00, "#F6E7B2"],
    [0.50, "#F8FAFC"],
    [1.00, "#1E3A8A"],
]
# Report card: better → worse, muted tints of the same warm family (plus a soft sage for "better")
SCALE_CARD = [
    [0.00, "#D9E3C6"],
    [0.50, "#F3E2B0"],
    [1.00, "#E5A090"],
]
