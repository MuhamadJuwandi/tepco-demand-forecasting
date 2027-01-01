"""Unit tests verifying leak-free scaling, gap-safe lags/windows, Prophet split, and dataset integrity."""

import numpy as np
import pandas as pd
import torch

from scripts.create_features import build_features_dataframe
from scripts.train_lstm import (
    FEATURES,
    LSTMModel,
    chronological_scale_and_window,
    compute_metrics,
)
from scripts.train_prophet import chronological_prophet_split


def test_chronological_scaler_prevents_future_test_leakage() -> None:
    rng = np.random.default_rng(42)
    train_part = rng.uniform(2000.0, 4000.0, size=(200, 4)).astype(np.float32)
    test_part = rng.uniform(2000.0, 4000.0, size=(50, 4)).astype(np.float32)
    # Inject a massive future spike ONLY in the test split
    test_part[25, 0] = 999_999.0

    full_series = np.vstack([train_part, test_part])
    x_train, y_train, x_test, y_test, scaler = chronological_scale_and_window(
        full_series, seq_length=24, train_ratio=0.8
    )

    assert scaler.data_max_[0] <= 4000.0
    assert x_train.max() <= 1.0001
    assert len(y_test) == 50
    assert x_test.shape == (50, 24, 4)
    assert x_train.shape[1:] == (24, 4)
    assert len(x_train) == len(y_train)


def test_gap_aware_features_and_lstm_windows_never_cross_discontinuity() -> None:
    # Build two contiguous hourly segments separated by a 6-month gap
    seg1_ts = pd.date_range("2023-01-01 00:00:00", periods=200, freq="h")
    seg2_ts = pd.date_range("2023-07-01 00:00:00", periods=200, freq="h")
    raw = pd.DataFrame(
        {
            "Datetime": list(seg1_ts) + list(seg2_ts),
            "Demand": [3000.0] * 200 + [5000.0] * 200,
            "Temperature": [5.0] * 200 + [33.0] * 200,
        }
    )

    featured = build_features_dataframe(raw)
    # Each 200h segment drops its own 168h warm-up -> 32 + 32 = 64 clean rows
    assert len(featured) == 64
    seg2_rows = featured[featured["Datetime"] >= pd.Timestamp("2023-07-01")]
    # Every July row must have July Demand (5000.0) as Lag_1h/Lag_168h, NEVER January's 3000.0
    assert (seg2_rows["Lag_1h"] == 5000.0).all()
    assert (seg2_rows["Lag_168h"] == 5000.0).all()

    # Verify LSTM windowing with timestamps drops any window straddling the gap
    ts_all = pd.Series(list(seg1_ts[:80]) + list(seg2_ts[:60]))
    arr = np.ones((140, 4), dtype=np.float32)
    x_tr, y_tr, x_te, y_te, _ = chronological_scale_and_window(
        arr, seq_length=24, train_ratio=0.7, timestamps=ts_all
    )
    # Train has 80 rows in seg1 (56 windows) + 18 rows in seg2 (<24, so 0 windows)
    assert len(x_tr) == 56
    assert len(y_tr) == 56
    # Test context starts at index 98-24=74: 6 rows in seg1 (ignored) + 60 rows in seg2 (36 windows)
    assert len(x_te) == 36
    assert len(y_te) == 36


def test_lstm_forward_pass_output_dimensions() -> None:
    model = LSTMModel(input_size=len(FEATURES), hidden_size=32, num_layers=2, output_size=1)
    batch_x = torch.randn(8, 24, len(FEATURES))
    out = model(batch_x)
    assert out.shape == (8, 1)
    assert torch.isfinite(out).all()


def test_featured_dataset_integrity_gap_safety_and_prophet_split_parity() -> None:
    df = pd.read_csv("data/processed/featured_dataset.csv")
    for col in FEATURES + ["Datetime", "Temp_Above_28", "Lag_1h", "Lag_168h"]:
        assert col in df.columns
        assert df[col].isna().sum() == 0

    dt = pd.to_datetime(df["Datetime"])
    assert dt.is_monotonic_increasing

    # Verify no row immediately after a gap inherits prior-segment Demand as Lag_1h
    diffs = dt.diff()
    gap_positions = df.index[diffs > pd.Timedelta(hours=1)].tolist()
    assert len(gap_positions) == 2
    for pos in gap_positions:
        assert df.loc[pos, "Lag_1h"] != df.loc[pos - 1, "Demand"]

    expected_hinge = np.maximum(0.0, df["Temperature"].to_numpy() - 28.0)
    assert np.allclose(df["Temp_Above_28"].to_numpy(), expected_hinge, atol=1e-4)

    # Verify Prophet split matches the identical 80/20 chronological boundary as LSTM
    tr_p, te_p = chronological_prophet_split(df, train_ratio=0.8)
    assert len(tr_p) == int(len(df) * 0.8)
    assert len(te_p) == len(df) - int(len(df) * 0.8)

    metrics = compute_metrics(np.array([3000.0, 4000.0]), np.array([3150.0, 3800.0]))
    assert metrics["mae"] == 175.0
    assert 4.0 <= metrics["mape"] <= 6.0
