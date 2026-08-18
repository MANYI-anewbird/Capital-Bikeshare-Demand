# 2025 Capital Bikeshare Demand Analysis

**The question:** Operators already know D.C. is busier in summer and on dry days. Before they stage bikes for tomorrow, can they know *how many* pickups the city will see — and where docks already run short?

This is a BA810 (Group 6) demand study. It is not a station-by-station optimizer. It is a **city-level daily forecast**: take four years of Capital Bikeshare rides plus weather, predict `total_pickup` for the next day, and use EDA to show which hubs empty at night.

**How we built that:** ~16 million rides cleaned into a daily frame, then **CatBoost with Bayesian search** (test **R² 0.834**) on holiday / weekend / season and weather. The full model comparison lives in Colab; the checked-in modeling notebook stops at feature selection and XGBoost.

Slides: [`docs/A06-slides.pdf`](docs/A06-slides.pdf). Report: [`docs/A06-report.pdf`](docs/A06-report.pdf). Colab: [A06 notebook](https://colab.research.google.com/drive/10uTzHQwv6FxMMWWbc_w48idcSWnHnW4Q).

Team: Hui Gao, Manyi Hong, Weian Huang, Zheyu Lin.

---

## Decision this supports

Capital Bikeshare ridership through August 2024 was **3.79 million** rides — **31.1%** above the same stretch of 2023. Growth without a demand number is how docks go empty at Union Station and sit full on the edge of the city.

Two decisions the work is built for:

1. **How many bikes tomorrow** — a city-wide pickup forecast from calendar and weather, before the day starts.
2. **Where shortage already shows** — night (17:00–24:00) and transit hubs. Station-level rebalancing is the *next* step in the report, not something we simulated.

---

## What we found

Working set: Capital Bikeshare **May 2020–August 2024** (~16 million rides, 916 stations) plus daily Visual Crossing weather (1,584 days). Four tables collapse to one city-day row: `total_pickup` + `is_holiday` / `is_weekend` / `season` + weather.

**The model that won is CatBoost, not XGBoost.** On the full feature group, Bayesian search reached **test R² 0.834**. Stacking the tuned models was close and a bit tighter on error (MAE **1,276**, RMSE **1,665**, R² **0.830**) — we still report CatBoost as the best single model. XGBoost + grid search reached 0.826. SVR did not fit this series (R² 0.009 before a scaler made it merely mediocre).

**When demand is high (and when it is not):**

- **Calendar:** summer; afternoon (11:00–17:00) and night (17:00–24:00); weekends; **non-holidays**.
- **Weather:** 20–30°C, light wind, dry / partly cloudy days lift pickups. Humidity, rain, wind, and cloud cover suppress them.
- **Place:** the busiest docks sit in central D.C. (New Hampshire Ave & T St NW, Union Station). Pickup–dropoff imbalance is worst at night and at those hubs. Outlying stations are quiet.

**What we would not claim:** this is not a rebalancing simulator, and it is not SHAP. The report’s next step is to forecast **dropoffs** as well as pickups so operators can see which docks will empty or overflow.

---

## How we got there (short)

| Step | Why it mattered | Test R² (where it applies) |
|---|---|---|
| Clean four tables → one city-day frame | 16M rides are not a model input; `total_pickup` is | — |
| Drop redundant weather; add holiday / weekend / season | Keep overall `temp`; drop sunrise/sunset and all-zero `snow` | — |
| Feature group I (all) vs II / III / V | SelectKBest, RFE, SFS, Ridge. Full group won for RF | RF 0.811 on group I |
| Six models, then grid / random / Bayesian | Same features, honest bake-off | CatBoost Bayesian **0.834** |
| Stacking the tuned models | Slightly lower MAE, not the best R² | 0.830 |

Untuned CatBoost already led (R² 0.819, MAE 1,317). Tuning added the last points; stacking did not overtake it on R².

---

## What’s in the repo

| Path | |
|---|---|
| [`docs/A06-slides.pdf`](docs/A06-slides.pdf) | 32-slide decision deck |
| [`docs/A06-report.pdf`](docs/A06-report.pdf) | Written report (notebook export) |
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Clean, features, EDA |
| [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) | Feature selection, RF / XGBoost |
| [`data/station_list.csv`](data/station_list.csv) | 916 stations |
| [`data/weather.csv`](data/weather.csv) | Daily D.C. weather |

`daily_rent_detail.csv` (~16M rows) and `usage_frequency.csv` are not in git. Download rides from [Capital Bikeshare system data](https://capitalbikeshare.com/system-data) and weather from [Visual Crossing](https://www.visualcrossing.com/). Point the notebooks at local copies. CatBoost, Bayesian search, and stacking are in the **Colab** notebook and the deck — not in `02_modeling.ipynb`.

---

## How we built it (technical)

Stack: pandas clean → `USFederalHolidayCalendar` + season flags → scikit-learn selection (SelectKBest / RFE / SFS / Ridge) → Decision Tree, Random Forest, SVR, Gradient Boosting, **XGBoost**, **CatBoost** → grid / random / Bayesian search → a stacking ensemble. Metrics: MAE, RMSE, R² on an 80/20 split (`random_state=42`).

**Target.** City-level `total_pickup` per day — not station-day, not trip duration. That is why the model can answer “how many bikes tomorrow” and cannot yet answer “which dock to truck.”

**Features we kept.** `is_holiday`, `is_weekend`, `season` (1–4). Weather: overall `temp` (not max / min / feels-like), humidity, precip / precipprob, windgust / windspeed, cloudcover, visibility, severerisk, `icon`. Dropped sunrise/sunset and `snow` (all zeros in this window). Categorical: `season`, `icon`.

**Selection.** Four groups. Group I (all features) was best for Random Forest (**R² 0.811**). Group II (SFS, 11 features) 0.788; group III (13) 0.796; Ridge group V (10) 0.774. XGBoost preferred the Ridge slice in that first pass (0.791) and then improved under grid search on group I.

**Bake-off (test R², feature group I).**

| Model | Original | Grid | Random | Bayesian |
|---|---|---|---|---|
| Decision Tree | 0.617 | 0.718 | 0.761 | 0.753 |
| Random Forest | 0.811 | 0.813 | 0.815 | 0.815 |
| SVR | 0.009 | 0.560 | 0.560 | 0.558 |
| Gradient Boosting | 0.814 | 0.820 | 0.826 | 0.824 |
| XGBoost | 0.781 | 0.826 | 0.823 | 0.822 |
| **CatBoost** | 0.819 | 0.833 | 0.815 | **0.834** |
| Stacking | 0.830 | — | — | — |

Untuned errors (same order as the deck): CatBoost MAE 1,317 / RMSE 1,720; stacking after the search MAE 1,276 / RMSE 1,665.

**What is not in `02_modeling.ipynb`.** That file is Manyi’s working pass: selection + RF / XGBoost. Reproduce the 0.834 number from [Colab](https://colab.research.google.com/drive/10uTzHQwv6FxMMWWbc_w48idcSWnHnW4Q) or the tables in `docs/A06-slides.pdf`.

**Limits.** Star of the study is *system* demand. No SHAP, no simulated trucking, no 12% / 8% availability lift. Those numbers are not in this project.

---

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place `daily_rent_detail.csv`, `usage_frequency.csv`, `station_list.csv`, and `weather.csv` where the notebooks read them (see [`data/README.md`](data/README.md)). Modeling expects a cleaned `final_df.csv` from the EDA notebook or Colab.

---

## License

MIT. See [LICENSE](LICENSE). Ride data remains Capital Bikeshare’s; weather remains Visual Crossing’s.
