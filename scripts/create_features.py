"""Gap-aware domain feature engineering for TEPCO Kanto hourly electricity load."""

import holidays
import pandas as pd


def assign_contiguous_segments(timestamps: pd.Series) -> pd.Series:
    """Assign an integer segment ID that increments whenever consecutive rows are != 1 hour apart."""
    dt = pd.to_datetime(timestamps)
    return (dt.diff() != pd.Timedelta(hours=1)).cumsum()


def build_features_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer calendar, Japanese holiday, cooling-hinge, and gap-safe lag/rolling features.

    All autoregressive lags (1h, 24h, 168h) and the causal 24h rolling mean are computed
    strictly within contiguous 1-hour segments so multi-month telemetry gaps never leak
    past-season demand into the first week of a new segment.
    """
    df = raw_df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    # 1. Calendar features
    df["Hour"] = df["Datetime"].dt.hour
    df["Month"] = df["Datetime"].dt.month
    df["DayOfWeek"] = df["Datetime"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeek"] >= 5

    # 2. Japanese statutory holidays
    jp_holidays = holidays.JP()
    df["IsHoliday"] = df["Datetime"].dt.date.apply(lambda d: d in jp_holidays)

    # 3. Gap-safe autoregressive lags & causal rolling mean per contiguous hourly segment
    seg_id = assign_contiguous_segments(df["Datetime"])
    grouped_demand = df.groupby(seg_id)["Demand"]
    df["Lag_1h"] = grouped_demand.shift(1)
    df["Lag_24h"] = grouped_demand.shift(24)
    df["Lag_168h"] = grouped_demand.shift(168)
    df["RollingMean_24h"] = grouped_demand.transform(
        lambda s: s.shift(1).rolling(window=24).mean()
    )

    # 4. Piecewise cooling-degree hinge feature (> 28C non-linear AC load)
    df["Temp_Above_28"] = (df["Temperature"] - 28.0).clip(lower=0.0)

    return df.dropna().reset_index(drop=True)


def create_features(
    input_file: str = "data/processed/final_dataset.csv",
    output_file: str = "data/processed/featured_dataset.csv",
) -> pd.DataFrame:
    """Load merged TEPCO + weather CSV, build gap-safe features, and persist output CSV."""
    raw_df = pd.read_csv(input_file)
    featured = build_features_dataframe(raw_df)
    featured.to_csv(output_file, index=False)
    print(
        f"Saved gap-safe featured dataset to {output_file} "
        f"({len(featured):,} rows; dropped {len(raw_df) - len(featured):,} warm-up/gap rows)."
    )
    return featured


if __name__ == "__main__":
    create_features()
