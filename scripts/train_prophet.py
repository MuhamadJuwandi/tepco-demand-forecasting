"""Facebook Prophet baseline aligned to the identical 80/20 chronological split as PyTorch LSTM."""

import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from scripts.train_lstm import compute_metrics


def chronological_prophet_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare sorted Prophet DataFrame and split on the same 80/20 ratio as train_lstm.py."""
    clean = df[["Datetime", "Demand", "Temperature"]].dropna().copy()
    clean["Datetime"] = pd.to_datetime(clean["Datetime"])
    clean = clean.sort_values("Datetime").reset_index(drop=True)
    prophet_df = clean.rename(columns={"Datetime": "ds", "Demand": "y"})

    split_idx = int(len(prophet_df) * train_ratio)
    return prophet_df.iloc[:split_idx].copy(), prophet_df.iloc[split_idx:].copy()


def train_prophet(
    input_file: str = "data/processed/featured_dataset.csv",
    model_output: str = "models/prophet_model.pkl",
    metrics_output: str = "models/prophet_metrics.json",
    train_ratio: float = 0.8,
) -> dict[str, float]:
    """Train Prophet with JP holidays + temperature regressor and evaluate on the 20% test split."""
    from prophet import Prophet

    df = pd.read_csv(input_file)
    train, test = chronological_prophet_split(df, train_ratio=train_ratio)
    print(f"Prophet chronological split -> train: {len(train):,}, test: {len(test):,}")

    model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
    model.add_country_holidays(country_name="JP")
    model.add_regressor("Temperature")
    model.fit(train)

    forecast = model.predict(test[["ds", "Temperature"]])
    metrics = compute_metrics(test["y"].to_numpy(), forecast["yhat"].to_numpy())
    metrics["train_rows"] = len(train)
    metrics["test_rows"] = len(test)
    print(
        f"Prophet Test Metrics -> MAE: {metrics['mae']:.2f} (10k kW), "
        f"RMSE: {metrics['rmse']:.2f} (10k kW), MAPE: {metrics['mape']:.2f}%"
    )

    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    os.makedirs("visualizations", exist_ok=True)
    joblib.dump(model, model_output)
    with open(metrics_output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fig1 = model.plot(forecast)
    fig1.savefig("visualizations/prophet_forecast.png")
    plt.close(fig1)

    fig2 = model.plot_components(forecast)
    fig2.savefig("visualizations/prophet_components.png")
    plt.close(fig2)

    return metrics


if __name__ == "__main__":
    train_prophet()
