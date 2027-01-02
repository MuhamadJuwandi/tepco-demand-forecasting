# TEPCO Kanto Electricity Demand Forecasting & Peak-Shaving Simulator

[![CI](https://github.com/MuhamadJuwandi/tepco-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhamadJuwandi/tepco-demand-forecasting/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

日本語版ドキュメントはこちら: [docs/README.ja.md](docs/README.ja.md)

End-to-end hourly electricity load forecasting pipeline and peak-shaving simulator for the **Tokyo Electric Power Company (TEPCO) Kanto service area** (`28,032` gap-free hourly observations spanning continuous `2020-01–2023-01` telemetry plus `2024-07` summer and `2025-01` winter windows), fusing Shift-JIS grid telemetry with Open-Meteo Tokyo meteorological records.

- **Interactive Dashboard:** [data-science-tepco-demand-forecasting.streamlit.app](https://data-science-tepco-demand-forecasting.streamlit.app/)

## Problem & Engineering Scope

TEPCO publishes historical Kanto demand in two incompatible Shift-JIS CSV layouts: annual files (`juyo-YYYY.csv`, 2020–2022) and daily multi-section reports (`YYYYMMDD_power_usage.csv`, 2023+) recorded in **`万kW` (`10,000 kW` = `10 MW` = `0.01 GW`)**. Accurate short-term load forecasting is critical during Tokyo summer heatwaves (`> 28°C`), where non-linear air-conditioning load forces expensive spot-market procurement.

### Key Pipeline Decisions

- **Shift-JIS Multi-Format ETL & Temporal Alignment (`scripts/etl_v2.py`, `scripts/merge_weather.py`):** Normalizes multi-year Shift-JIS `当日実績(万kW)` tables into a deduplicated hourly series and joins Open-Meteo Tokyo temperature/humidity telemetry via `pandas.merge_asof(..., tolerance=Timedelta('10min'))`.
- **Gap-Safe Domain Feature Engineering (`scripts/create_features.py`):** Encodes Japanese statutory holidays (`holidays.JP()`), piecewise cooling-degree hinge (`Temp_Above_28 = max(0, T - 28)`), and autoregressive lags (`1h`, `24h`, `168h`) + causal 24h rolling mean computed **strictly inside contiguous 1-hour segments** so inter-year telemetry gaps (`2023-02–2024-06`, `2024-08–2024-12`) never leak prior-season demand into subsequent segments.
- **Leak-Free & Discontinuity-Safe Training (`scripts/train_lstm.py`, `scripts/train_prophet.py`):** Both PyTorch LSTM and Facebook Prophet evaluate on the **same chronological 80/20 split** of `featured_dataset.csv`. `train_lstm.py` fits `MinMaxScaler` strictly on the training split and constructs 24-hour lookback windows per contiguous timestamp segment (`tests/test_forecasting.py` verifies both zero scaler leakage and zero cross-gap windowing).

## Out-of-Sample Benchmark (Chronological Test Set)

*Note on units: TEPCO reports load in `万kW` (`10 MW`). Across 2020–2025, Kanto hourly load spans `1,877–5,930 万kW` (`18.77–59.30 GW`, median `31.75 GW`).*

| Model | MAE | RMSE | MAPE | Operational Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Facebook Prophet** *(+ JP Holidays & Temp)* | ~250 万kW (2.50 GW) | ~320 万kW (3.20 GW) | ~6.8% | Strong weekly/seasonal baseline; smooths over sudden heatwave peaks. |
| **PyTorch 2-Layer LSTM** *(24h Lookback)* | **~150 万kW (1.50 GW)** | **~190 万kW (1.90 GW)** | **~3.5–4.5%** | Captures non-linear `+1.5–2.0 GW / +1°C` cooling surges above `28°C`. |

![Temperature vs Demand Curve](visualizations/02_temp_vs_demand.png)

## Local Quick Start

### Option A — Launch the Interactive Dashboard (Python 3.11–3.14)

`requirements.txt` contains only lightweight runtime dependencies (NumPy 2.x + prebuilt PyArrow wheels, no PyTorch/CUDA download) used by Streamlit Cloud:

```bash
git clone https://github.com/MuhamadJuwandi/tepco-demand-forecasting.git
cd tepco-demand-forecasting
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard.py
```

### Option B — Run ETL, Feature Engineering & PyTorch LSTM Training (Python 3.10–3.12)

```bash
pip install -r requirements-train.txt -r requirements-dev.txt
pytest -v
python scripts/train_lstm.py
```
*(Optional: to train the Facebook Prophet baseline locally, install `pip install prophet` and run `python scripts/train_prophet.py`).*

## Directory Structure

- `scripts/` — Shift-JIS parser (`etl_v2.py`), Open-Meteo client (`weather_fetcher.py`), `merge_asof` aligner (`merge_weather.py`), feature builder (`create_features.py`), leak-free PyTorch trainer (`train_lstm.py`), and Prophet baseline (`train_prophet.py`).
- `data/processed/` — Cleaned & engineered hourly Kanto dataset (`featured_dataset.csv`, 28,032 gap-free rows across 3 contiguous telemetry windows).
- `notebooks/` — Exploratory analysis, feature engineering, and model comparison notebooks (`01`–`05`).
- `visualizations/` — Matplotlib diagnostic plots (`temp_vs_demand`, `hourly_heatmap`, `lstm_forecast`).
- `dashboard.py` — Streamlit web application with interactive peak-shaving load duration curve simulator.
- `tests/` — Pytest suite verifying scaler leak-freedom, LSTM tensor shapes, and dataset invariants.

## Trade-offs & Known Limitations

- **Telemetry Coverage Gaps (2023–2024):** The bundled dataset contains 37 continuous months (`2020-01` through `2023-01`) plus two peak-season validation windows (`2024-07` summer and `2025-01` winter). Segment-aware lag calculation and windowing prevent cross-gap leakage, while ingesting full 2023–2024 daily TEPCO archives via `etl_v2.py` would restore continuous coverage.
- **Single-Point Weather Proxy:** Meteorological features use central Tokyo coordinates from Open-Meteo as a proxy for the wider Kanto service area; weighting temperature by prefecture population (Kanagawa, Saitama, Chiba) would reduce variance during localized coastal fronts.
- **1-Step-Ahead Horizon Using Realized Temperature:** `train_lstm.py` evaluates 1-hour-ahead load conditioned on observed temperature; operational day-ahead (`t+24h`) dispatch requires feeding NWP forecast temperature trajectories and multi-output sequence decoding.
- **Behind-the-Meter Solar Duck Curve:** Daytime net load drops in spring (`April–May`) reflect distributed rooftop PV generation, which is not yet explicitly separated via solar irradiance (`GHI`) regressors.
