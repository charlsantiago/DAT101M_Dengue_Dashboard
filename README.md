# Metro Manila Dengue Dashboard

A dashboard of dengue cases in Mandaluyong, Muntinlupa and Navotas from January 2008 to December 2022. It is meant for City Health Offices (CHO / CESU), DOH dengue surveillance staff, the City Environment and Natural Resources Office (CENRO), and City Engineering.

## 1. How to run app.py

1. Install what the app needs (only needed the first time): `pip install -r requirements.txt`
2. In the same folder as `app.py`, run: `python app.py`
3. Open http://127.0.0.1:8051 in your browser.

That opens the dashboard (Views 1–3).

## 2. Files

| File/Folder | What it does |
|---|---|
| `app.py` | The dashboard itself. This is the file you run. |
| `src/` | Helper files that `app.py` uses behind the scenes. |
| `src/__init__.py` | Marks `src/` as a folder the dashboard can load helpers from. |
| `src/data_loader.py` | Reads the dengue, population and map files from the local `data/` folder. |
| `src/faq_loader.py` | Loads the questions and answers shown on the FAQ page. |
| `src/palette.py` | The colour scheme used on every chart (cities, dengue, rainfall and so on). |
| `assets/` | Style sheets that control how the page looks. |
| `data/` | The main data files (dengue cases, population, maps). The app reads only these local files. |
| `data/extra/` | Extra files used in View 3, such as rainfall, sanitation and flood information. |
| `data/faq/` | The text for the Frequently Asked Questions page. |
| `requirements.txt` | The list of add-ons to install before the first run. |
| `README.md` | This guide. |

## 3. Views

**View 1 · Overview** — A snapshot of the dengue situation: total cases, the average monthly rate, which city is highest, and the peak outbreak month, plus a disease ranking, a trend chart and a map.

**View 2 · Drill down** — Pick a year (from the dropdown or a Quick pick chip) to see which months in that year sat above the usual pattern. A star marks a spike year; a triangle marks a year that was above average.

**View 3 · Explain** — Places rainfall, climate and neighbourhood conditions (sanitation, flooding, crowding and health access) next to dengue, so you can see what tends to go with outbreaks. These are patterns that go together, not proof of cause.

**Guide** — The ? Guide button in the header opens a short tour of the dashboard. You can open it again at any time.

**FAQ** — The ❓ FAQ button opens a plain list of frequent questions and answers. Use ← Back to dashboard (or the header button again) to return; your filters stay as they were.

## 4. Filters

These sit in the green header and apply to every view:

- **Cities / Barangays** — Show all three cities, show them by barangay, or focus on one city (Mandaluyong, Muntinlupa or Navotas). After you change this, click **Apply filters**. You can also click a city on the map to focus on it.
- **Time range** — Choose how much history to show: quick picks (Last 6 months, Last 12 months, Last 3 years, Last 5 years, or All time), a single year, a custom start and end month, or the month slider. Click **Apply** in the picker to use a custom range.
- **Metric** — **Rate / 100k** compares risk between cities of different size; **Total cases** shows the workload (beds, test kits, field teams).
- **Apply filters** — Updates the page after you change the city (or barangay) list.

Elsewhere on the page:

- **Play bar** (under View 1) — Steps through the chosen time range month by month (Play, Pause, back/forward, Replay, or Full view).
- **Disease Burden** — Switch between cases in the latest month and a running total.
- **Trend over time** — Switch between the month-by-month line chart and Seasonality (City/Year), which groups the years under each calendar month.
- **View 2 year** — The Year dropdown or Quick pick chips choose which year the drill-down chart uses.
- **Precipitation map** (View 3) — Overlay rainfall or the SPI-3 wetness index, and look at all months or one calendar month.

## 5. References

The data sources listed at the bottom of the dashboard:

1. [Philippines - Subnational Administrative Boundaries (HDX)](https://data.humdata.org/dataset/cod-ab-phl)
2. [CCHAIN (Kaggle)](https://www.kaggle.com/datasets/thinkdatasci/project-cchain)
3. [DOH PIDSR](https://doh.gov.ph/health-statistics/pidsr)
4. [GADM](https://gadm.org/)
5. [Thinking Machines / CCHAIN](https://thinkingmachines.github.io/project-cchain/)
