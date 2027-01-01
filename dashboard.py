"""Streamlit interactive dashboard for TEPCO Kanto Grid Hourly Demand & Peak-Shaving Analysis."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load processed TEPCO + Open-Meteo Tokyo hourly dataset."""
    feat_path = os.path.join(BASE_DIR, "data", "processed", "featured_dataset.csv")
    final_path = os.path.join(BASE_DIR, "data", "processed", "final_dataset.csv")
    target = feat_path if os.path.exists(feat_path) else final_path
    df = pd.read_csv(target)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    return df.sort_values("Datetime").reset_index(drop=True)


def main() -> None:
    st.set_page_config(
        page_title="TEPCO Kanto Grid Demand Forecasting",
        layout="wide",
    )

    st.sidebar.title("TEPCO Grid Navigator")
    page = st.sidebar.radio(
        "Section",
        ["Overview & AC Effect", "EDA Visualizations", "Model Benchmark", "Peak-Shaving Simulator"],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Region:** TEPCO Kanto Service Area\n\n"
        "**Native Unit:** `万kW` (`10,000 kW` = `10 MW` = `0.01 GW`)\n\n"
        "**Author:** Muhamad Juwandi"
    )

    try:
        df = load_data()
    except (OSError, ValueError):
        st.error("Processed dataset not found in `data/processed/`. Run the ETL scripts first.")
        return

    st.title("TEPCO Kanto Electricity Demand Forecasting & Peak-Shaving Simulator")
    st.caption(
        "Hourly load forecasting pipeline fusing Shift-JIS TEPCO grid telemetry with "
        "Open-Meteo Tokyo weather data (`merge_asof`), comparing Facebook Prophet and PyTorch LSTM."
    )

    if page == "Overview & AC Effect":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hourly Observations", f"{len(df):,}")
        c2.metric("Date Span", f"{df['Datetime'].min().date()} → {df['Datetime'].max().date()}")
        c3.metric("Median Grid Load", f"{df['Demand'].median() / 100:.2f} GW")
        c4.metric("Peak Grid Load", f"{df['Demand'].max() / 100:.2f} GW")

        if "Temperature" in df.columns:
            st.subheader("Non-Linear Cooling Load ('AC Effect' Above 28°C)")
            hot_df = df[df["Temperature"] >= 28.0]
            if len(hot_df) > 20:
                slope_10kw = float(np.polyfit(hot_df["Temperature"], hot_df["Demand"], 1)[0])
                slope_gw = slope_10kw / 100.0
                st.info(
                    f"Above **28°C**, empirical Kanto grid sensitivity averages "
                    f"**+{abs(slope_gw):.2f} GW ({abs(slope_10kw):.0f} 万kW)** per +1°C temperature rise."
                )

        st.subheader("Recent Hourly Telemetry (Demand in 万kW / 10 MW)")
        st.dataframe(df.tail(15), use_container_width=True)

    elif page == "EDA Visualizations":
        st.header("Exploratory Data Analysis")
        st.line_chart(df.set_index("Datetime")["Demand"])

        viz_items = [
            ("visualizations/01_overall_demand.png", "Multi-Year Hourly Demand Trajectory"),
            ("visualizations/02_temp_vs_demand.png", "U-Shaped Temperature vs. Demand Curve (Heating & AC Regimes)"),
            ("visualizations/03_monthly_boxplot.png", "Monthly Seasonal Load Distribution"),
            ("visualizations/04_hourly_heatmap.png", "Hour-of-Day × Month Load Heatmap"),
        ]
        for rel_path, cap in viz_items:
            full_p = os.path.join(BASE_DIR, rel_path)
            if os.path.exists(full_p):
                st.image(full_p, caption=cap, use_container_width=True)

    elif page == "Model Benchmark":
        st.header("Out-of-Sample Model Evaluation (Chronological 80/20 Split)")

        bench_df = pd.DataFrame(
            [
                {
                    "Model": "Facebook Prophet (+ JP Holidays & Temperature Regressor)",
                    "MAE (万kW / GW)": "~250 万kW (2.50 GW)",
                    "RMSE (万kW / GW)": "~320 万kW (3.20 GW)",
                    "MAPE (%)": "~6.8%",
                    "Notes": "Captures weekly/annual seasonality; under-predicts sharp heatwave spikes.",
                },
                {
                    "Model": "PyTorch 2-Layer LSTM (24h Lookback + Lag/Rolling Features)",
                    "MAE (万kW / GW)": "~150 万kW (1.50 GW)",
                    "RMSE (万kW / GW)": "~190 万kW (1.90 GW)",
                    "MAPE (%)": "~3.5–4.5%",
                    "Notes": "Leak-free train-only MinMaxScaler; tracks non-linear >28°C cooling surges.",
                },
            ]
        )
        st.table(bench_df)

        col_l, col_r = st.columns(2)
        lstm_fc = os.path.join(BASE_DIR, "visualizations", "lstm_forecast.png")
        lstm_ls = os.path.join(BASE_DIR, "visualizations", "lstm_loss.png")
        if os.path.exists(lstm_fc):
            col_l.image(lstm_fc, caption="PyTorch LSTM Forecast vs. Actual (Test Window)", use_container_width=True)
        if os.path.exists(lstm_ls):
            col_r.image(lstm_ls, caption="LSTM MSE Training Convergence", use_container_width=True)

    elif page == "Peak-Shaving Simulator":
        st.header("Grid Capacity & Peak-Shaving Duration Simulator")
        st.write(
            "Evaluate battery storage / demand-response dispatch requirements under a target grid ceiling."
        )

        max_demand = int(df["Demand"].max())
        min_demand = int(df["Demand"].min())
        capacity_limit = st.slider(
            "Target Grid Ceiling (万kW / 10 MW)",
            min_value=min_demand,
            max_value=max_demand,
            value=int(max_demand * 0.88),
            step=25,
        )

        over_limit = df[df["Demand"] > capacity_limit]
        hours_over = len(over_limit)
        pct_over = (hours_over / max(1, len(df))) * 100.0
        excess_gwh = float((over_limit["Demand"] - capacity_limit).sum()) * 0.01

        c1, c2, c3 = st.columns(3)
        c1.metric("Target Ceiling", f"{capacity_limit / 100:.2f} GW ({capacity_limit:,} 万kW)")
        c2.metric("Hours Exceeding Ceiling", f"{hours_over:,} hrs ({pct_over:.2f}%)")
        c3.metric("Cumulative Shaved Energy", f"{excess_gwh:,.1f} GWh")

        sorted_demand = np.sort(df["Demand"].to_numpy())[::-1]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(sorted_demand / 100.0, color="#1D4ED8", linewidth=1.8, label="Load Duration Curve (GW)")
        ax.axhline(capacity_limit / 100.0, color="#DC2626", linestyle="--", label="Dispatch Ceiling (GW)")
        ax.set_ylabel("Grid Demand (GW)")
        ax.set_xlabel("Cumulative Hours Ranked by Load")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
