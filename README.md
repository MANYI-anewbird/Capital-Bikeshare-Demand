# Capital Bikeshare Demand Forecast

Predict next-day Capital Bikeshare pickups in Washington, D.C., and show where stations run short.

BA810 Group 6 (Hui Gao, Manyi Hong, Weian Huang, Zheyu Lin). Course archive of the final report, slides, and working notebooks.

**Colab (full pipeline):** [A06 notebook](https://colab.research.google.com/drive/10uTzHQwv6FxMMWWbc_w48idcSWnHnW4Q)

---

## What we built

Four public tables — ~16M rides (May 2020–August 2024), station list, daily station pickup/dropoff, and Visual Crossing weather — cleaned into a **city-level daily** frame (`total_pickup` + holiday / weekend / season + weather).

1. **EDA** — summer afternoons and non-holiday weekdays are busiest; 20–30°C, light wind, and dry/partly-cloudy days lift demand; humidity, rain, wind, and cloud cover suppress it. The top stations sit in central D.C. (Union Station, New Hampshire Ave & T St NW). Pickup–dropoff imbalance is worst at night (17:00–24:00) and at transit hubs.
2. **Features** — drop redundant weather columns (keep overall `temp`, drop sunrise/sunset and all-zero `snow`); add `is_holiday`, `is_weekend`, `season`.
3. **Selection** — SelectKBest, RFE, forward/backward SFS, Ridge. Full feature group I worked best for Random Forest (R² 0.811).
4. **Models** — Decision Tree, Random Forest, SVR, Gradient Boosting, XGBoost, CatBoost, then a stacking ensemble. Grid / random / Bayesian search on each.

**Best model: CatBoost + Bayesian optimization, test R² 0.834** (MAE 1,317 before stacking; stacking MAE 1,276 / R² 0.830). XGBoost + grid search reached 0.826. SVR did not fit this series.

Station-level rebalancing is **recommended, not simulated**. Next step in the report is to forecast dropoffs as well as pickups so operators can see which docks will empty or overflow.

---

## Repo layout

| Path | |
|---|---|
| [`docs/A06-slides.pdf`](docs/A06-slides.pdf) | 32-slide final deck |
| [`docs/A06-report.pdf`](docs/A06-report.pdf) | Written report (notebook export) |
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Cleaning, feature engineering, EDA |
| [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) | Feature selection, RF / XGBoost tuning |
| [`data/station_list.csv`](data/station_list.csv) | 916 stations |
| [`data/weather.csv`](data/weather.csv) | Daily DC weather |

`daily_rent_detail.csv` (~16M rows) and `usage_frequency.csv` are not in git. Download rides from [Capital Bikeshare system data](https://capitalbikeshare.com/system-data) and weather from [Visual Crossing](https://www.visualcrossing.com/). Point the notebooks at local copies named `daily_rent_detail.csv` and `usage_frequency.csv`.

---

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open the notebooks in Jupyter or the Colab link above. Modeling expects a cleaned `final_df.csv` (built in the EDA notebook / Colab).

---

## License

MIT. See [LICENSE](LICENSE). Ride data remains Capital Bikeshare’s; weather remains Visual Crossing’s.
