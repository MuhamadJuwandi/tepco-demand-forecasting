"""Leak-free PyTorch 2-layer LSTM training and evaluation pipeline for TEPCO Kanto grid load."""

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

FEATURES = ["Demand", "Temperature", "RollingMean_24h", "Lag_24h"]


class ElectricDemandDataset(Dataset):
    """PyTorch Dataset wrapping 24-hour lookback windows and next-hour demand targets."""

    def __init__(self, x_arr: np.ndarray, y_arr: np.ndarray) -> None:
        self.x = torch.tensor(x_arr, dtype=torch.float32)
        self.y = torch.tensor(y_arr, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class LSTMModel(nn.Module):
    """2-layer stacked LSTM regressor with dropout for hourly grid load forecasting."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


def _build_windows(
    scaled: np.ndarray,
    seq_length: int,
    timestamps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding (seq_length -> next-step) windows without crossing timestamp gaps."""
    x_list, y_list = [], []

    if timestamps is None:
        segments = [range(len(scaled))]
    else:
        dt = pd.to_datetime(timestamps)
        seg_ids = (pd.Series(dt).diff() != pd.Timedelta(hours=1)).cumsum().to_numpy()
        segments = [np.flatnonzero(seg_ids == sid) for sid in np.unique(seg_ids)]

    for seg in segments:
        if len(seg) <= seq_length:
            continue
        start_idx = int(seg[0])
        end_idx = int(seg[-1]) + 1
        seg_arr = scaled[start_idx:end_idx]
        for i in range(len(seg_arr) - seq_length):
            x_list.append(seg_arr[i : i + seq_length])
            y_list.append(seg_arr[i + seq_length, 0])  # Column 0 is Demand

    if not x_list:
        return (
            np.empty((0, seq_length, scaled.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.asarray(x_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32)


def chronological_scale_and_window(
    data: np.ndarray,
    seq_length: int = 24,
    train_ratio: float = 0.8,
    timestamps: np.ndarray | pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """Split time series chronologically FIRST, fit MinMaxScaler strictly on train, then window.

    Prevents test-set extreme values (future summer/winter peaks) from leaking into
    the training normalization bounds, and when `timestamps` are supplied ensures no
    lookback window ever crosses a multi-hour telemetry gap.
    """
    if len(data) <= seq_length + 2:
        raise ValueError("Time series is shorter than required lookback sequence length.")

    split_raw = int(len(data) * train_ratio)
    if split_raw <= seq_length:
        raise ValueError("Training split must exceed seq_length.")

    train_raw = data[:split_raw]
    # Prepend last seq_length training steps as causal history for the first test prediction;
    # if a timestamp gap sits at the split boundary, _build_windows drops any cross-gap window.
    test_with_context_raw = data[split_raw - seq_length :]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_with_context_raw)

    train_ts = None
    test_ts = None
    if timestamps is not None:
        ts_arr = pd.to_datetime(timestamps).to_numpy()
        train_ts = ts_arr[:split_raw]
        test_ts = ts_arr[split_raw - seq_length :]

    x_train, y_train = _build_windows(train_scaled, seq_length, timestamps=train_ts)
    x_test, y_test = _build_windows(test_scaled, seq_length, timestamps=test_ts)
    return x_train, y_train, x_test, y_test, scaler


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE (in TEPCO 10k kW / 10 MW units), and MAPE (%)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2)}


def train_lstm_torch(
    input_file: str = "data/processed/featured_dataset.csv",
    model_output: str = "models/lstm_model.pth",
    scaler_output: str = "models/scaler.pkl",
    metrics_output: str = "models/metrics.json",
    num_epochs: int = 10,
    seq_length: int = 24,
) -> dict[str, float]:
    """Train leak-free 2-layer LSTM on TEPCO hourly load and persist artifacts."""
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(input_file)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    data = df[FEATURES].to_numpy(dtype=np.float32)
    x_train, y_train, x_test, y_test, scaler = chronological_scale_and_window(
        data,
        seq_length=seq_length,
        train_ratio=0.8,
        timestamps=df["Datetime"].to_numpy(),
    )

    train_loader = DataLoader(ElectricDemandDataset(x_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(ElectricDemandDataset(x_test, y_test), batch_size=64, shuffle=False)

    model = LSTMModel(input_size=len(FEATURES), hidden_size=64, num_layers=2, output_size=1).to(
        device
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_losses = []
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device).unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        epoch_loss = running_loss / max(1, len(train_loader))
        train_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{num_epochs} - MSE Loss: {epoch_loss:.6f}")

    model.eval()
    preds_list, actuals_list = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs.to(device))
            preds_list.extend(outputs.cpu().numpy().flatten())
            actuals_list.extend(targets.numpy().flatten())

    dummy_pred = np.zeros((len(preds_list), len(FEATURES)))
    dummy_pred[:, 0] = np.asarray(preds_list)
    pred_inv = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_act = np.zeros((len(actuals_list), len(FEATURES)))
    dummy_act[:, 0] = np.asarray(actuals_list)
    y_inv = scaler.inverse_transform(dummy_act)[:, 0]

    metrics = compute_metrics(y_inv, pred_inv)
    metrics["train_windows"] = len(x_train)
    metrics["test_windows"] = len(x_test)
    metrics["seq_length"] = seq_length
    print(
        f"LSTM Test Metrics -> MAE: {metrics['mae']:.2f} (10k kW), "
        f"RMSE: {metrics['rmse']:.2f} (10k kW), MAPE: {metrics['mape']:.2f}%"
    )

    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    os.makedirs("visualizations", exist_ok=True)
    torch.save(model.state_dict(), model_output)
    joblib.dump(scaler, scaler_output)
    with open(metrics_output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(12, 6))
    plt.plot(y_inv[-200:], label="Actual (10k kW)")
    plt.plot(pred_inv[-200:], label="Predicted (10k kW)")
    plt.title("PyTorch LSTM Hourly Forecast - Final 200 Test Hours")
    plt.legend()
    plt.tight_layout()
    plt.savefig("visualizations/lstm_forecast.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train MSE Loss")
    plt.title("LSTM Training Convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig("visualizations/lstm_loss.png")
    plt.close()

    return metrics


if __name__ == "__main__":
    train_lstm_torch()
