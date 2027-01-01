"""Unit tests verifying leak-free time-series scaling, LSTM tensor shapes, and dataset invariants."""

import numpy as np
import pandas as pd
import torch

from scripts.train_lstm import (
    FEATURES,
    LSTMModel,
    chronological_scale_and_window,
    compute_metrics,
)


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

    # Scaler max must strictly reflect training split (<= 4000), never the 999,999 test spike
    assert scaler.data_max_[0] <= 4000.0
    assert x_train.max() <= 1.0001
    # All 50 test targets and windows are preserved via causal lookback context
    assert len(y_test) == 50
    assert x_test.shape == (50, 24, 4)
    assert x_train.shape[1:] == (24, 4)
    assert len(x_train) == len(y_train)


def test_lstm_forward_pass_output_dimensions() -> None:
    model = LSTMModel(input_size=len(FEATURES), hidden_size=32, num_layers=2, output_size=1)
    batch_x = torch.randn(8, 24, len(FEATURES))
    out = model(batch_x)
    assert out.shape == (8, 1)
    assert torch.isfinite(out).all()


def test_featured_dataset_integrity_and_hinge_feature() -> None:
    df = pd.read_csv("data/processed/featured_dataset.csv")
    for col in FEATURES + ["Datetime", "Temp_Above_28"]:
        assert col in df.columns
        assert df[col].isna().sum() == 0

    dt = pd.to_datetime(df["Datetime"])
    assert dt.is_monotonic_increasing

    expected_hinge = np.maximum(0.0, df["Temperature"].to_numpy() - 28.0)
    assert np.allclose(df["Temp_Above_28"].to_numpy(), expected_hinge, atol=1e-4)

    metrics = compute_metrics(np.array([3000.0, 4000.0]), np.array([3150.0, 3800.0]))
    assert metrics["mae"] == 175.0
    assert 4.0 <= metrics["mape"] <= 6.0
