"""Lightweight serving smoke tests (must pass with requirements.txt only on Python 3.11-3.14)."""

import pyarrow as pa
import streamlit as st

import dashboard


def test_serving_pyarrow_and_dataset_loading() -> None:
    assert pa.__version__
    assert st.__version__

    df = dashboard.load_data()
    assert len(df) == 28_032
    # Explicitly verify PyArrow conversion (mirrors st.dataframe / st.table serialization)
    arrow_tbl = pa.Table.from_pandas(df.tail(15))
    assert arrow_tbl.num_rows == 15


def test_serving_metrics_and_plotly_figures() -> None:
    df = dashboard.load_data()
    lstm_m, prophet_m = dashboard.load_model_metrics()
    assert float(lstm_m["mape"]) > 0
    assert float(prophet_m["mape"]) > 0

    daily_fig = dashboard.build_daily_demand_figure(df)
    assert len(daily_fig.data) == 2

    ldc_fig = dashboard.build_load_duration_figure(df, capacity_limit=4500)
    assert len(ldc_fig.data) == 1
