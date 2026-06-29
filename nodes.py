"""Deterministic pipeline node functions.

Every function here is a pure, deterministic Python function: given the
same inputs (state + config) it returns the same output. No network
calls, no wall-clock dependencies, no global mutation.

LangGraph wraps these nodes; agents narrate around them but never alter
their behaviour.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

# Headless backend so matplotlib doesn't require a display.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

from ..config import PipelineConfig

log = logging.getLogger(__name__)

FEATURE_COLS = ["day_index", "sin_doy", "cos_doy", "sin_semi", "cos_semi"]
TARGET_COL = "temp_mean_c"


# ---------------------------------------------------------------------------
# Node 1 — Generate 180 days of synthetic daily weather
# ---------------------------------------------------------------------------
def generate_synthetic_weather(config: PipelineConfig) -> pd.DataFrame:
    """Create deterministic synthetic daily weather for `config.history_days`.

    Columns: date, temp_mean_c, temp_min_c, temp_max_c, humidity_pct,
    precip_mm, wind_kph. A small fraction of values is intentionally
    corrupted (NaN / out-of-range) so the cleaning node has work to do.
    """
    rng = np.random.default_rng(config.seed)
    n = config.history_days

    dates = pd.date_range(start=config.start_date, periods=n, freq="D")
    doy = dates.dayofyear.to_numpy()

    # Annual + semi-annual seasonality, mild linear trend, gaussian noise.
    seasonal = 10.0 * np.sin(2 * np.pi * (doy - 80) / 365.0)
    semi = 2.0 * np.sin(4 * np.pi * doy / 365.0)
    trend = np.linspace(0.0, 1.5, n)
    noise = rng.normal(0.0, 1.5, size=n)
    temp_mean = 15.0 + seasonal + semi + trend + noise

    daily_range = 6.0 + rng.normal(0.0, 0.8, size=n)
    temp_min = temp_mean - daily_range / 2.0
    temp_max = temp_mean + daily_range / 2.0

    humidity = np.clip(65.0 + rng.normal(0.0, 8.0, size=n) - 0.3 * (temp_mean - 15.0), 10.0, 100.0)
    precip = np.clip(rng.gamma(shape=1.2, scale=1.5, size=n) - 0.6, 0.0, None)
    wind = np.clip(10.0 + rng.normal(0.0, 3.0, size=n), 0.0, None)

    df = pd.DataFrame({
        "date": dates,
        "temp_mean_c": temp_mean,
        "temp_min_c": temp_min,
        "temp_max_c": temp_max,
        "humidity_pct": humidity,
        "precip_mm": precip,
        "wind_kph": wind,
    })

    # Inject a deterministic set of "dirty" rows (~3%) so cleaning matters.
    n_dirty = max(1, int(n * 0.03))
    dirty_idx = rng.choice(n, size=n_dirty, replace=False)
    df.loc[dirty_idx[: n_dirty // 2], "temp_mean_c"] = np.nan
    df.loc[dirty_idx[n_dirty // 2 :], "humidity_pct"] = 999.0  # out-of-range

    log.info("Generated %d synthetic daily rows (%d dirty).", len(df), n_dirty)
    return df


# ---------------------------------------------------------------------------
# Node 2 — Clean data
# ---------------------------------------------------------------------------
def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Clip out-of-range values, interpolate missing, enforce dtypes."""
    df = raw.copy()
    df = df.sort_values("date").reset_index(drop=True)

    # Plausibility clipping
    df["humidity_pct"] = df["humidity_pct"].where(df["humidity_pct"].between(0, 100))
    df["precip_mm"] = df["precip_mm"].clip(lower=0.0)
    df["wind_kph"] = df["wind_kph"].clip(lower=0.0)

    # Numeric interpolation (deterministic: time-ordered linear interp)
    numeric_cols = [c for c in df.columns if c != "date"]
    df[numeric_cols] = (
        df[numeric_cols]
        .interpolate(method="linear", limit_direction="both")
        .ffill()
        .bfill()
    )

    # Enforce min <= mean <= max
    df["temp_min_c"] = np.minimum(df["temp_min_c"], df["temp_mean_c"])
    df["temp_max_c"] = np.maximum(df["temp_max_c"], df["temp_mean_c"])

    log.info("Cleaned dataset: %d rows, %d NaNs remaining.",
             len(df), int(df[numeric_cols].isna().sum().sum()))
    return df


# ---------------------------------------------------------------------------
# Node 3 — Engineer seasonal features
# ---------------------------------------------------------------------------
def engineer_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Add day_index + annual/semi-annual sin/cos seasonal features."""
    df = clean.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["day_index"] = np.arange(len(df), dtype=float)
    doy = df["date"].dt.dayofyear.to_numpy()
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.0)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.0)
    df["sin_semi"] = np.sin(4 * np.pi * doy / 365.0)
    df["cos_semi"] = np.cos(4 * np.pi * doy / 365.0)
    return df


# ---------------------------------------------------------------------------
# Node 4 — Train LinearRegression
# ---------------------------------------------------------------------------
@dataclass
class TrainResult:
    model: LinearRegression
    metrics: Dict[str, float]
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def train_model(features: pd.DataFrame, config: PipelineConfig) -> TrainResult:
    """Fit LinearRegression on all-but-last `test_size_days` days."""
    if len(features) <= config.test_size_days + 5:
        raise ValueError("Not enough history to train and evaluate.")

    split = len(features) - config.test_size_days
    train_df = features.iloc[:split].copy()
    test_df = features.iloc[split:].copy()

    X_train = train_df[FEATURE_COLS].to_numpy()
    y_train = train_df[TARGET_COL].to_numpy()
    X_test = test_df[FEATURE_COLS].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    metrics = {
        "train_mae": float(mean_absolute_error(y_train, y_pred_train)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        "train_r2": float(r2_score(y_train, y_pred_train)),
        "test_mae": float(mean_absolute_error(y_test, y_pred_test)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
        "test_r2": float(r2_score(y_test, y_pred_test)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    }
    log.info("Trained LinearRegression — test MAE=%.3f RMSE=%.3f R2=%.3f",
             metrics["test_mae"], metrics["test_rmse"], metrics["test_r2"])
    return TrainResult(model=model, metrics=metrics, train_df=train_df, test_df=test_df)


# ---------------------------------------------------------------------------
# Node 5 — Forecast next 30 days
# ---------------------------------------------------------------------------
def forecast_future(
    model: LinearRegression,
    features: pd.DataFrame,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Extend the feature grid by `config.forecast_days` and predict."""
    last_date = pd.to_datetime(features["date"].iloc[-1])
    last_idx = float(features["day_index"].iloc[-1])

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=config.forecast_days,
        freq="D",
    )
    future = pd.DataFrame({"date": future_dates})
    future["day_index"] = last_idx + np.arange(1, config.forecast_days + 1, dtype=float)
    doy = future["date"].dt.dayofyear.to_numpy()
    future["sin_doy"] = np.sin(2 * np.pi * doy / 365.0)
    future["cos_doy"] = np.cos(2 * np.pi * doy / 365.0)
    future["sin_semi"] = np.sin(4 * np.pi * doy / 365.0)
    future["cos_semi"] = np.cos(4 * np.pi * doy / 365.0)

    future["forecast_temp_mean_c"] = model.predict(future[FEATURE_COLS].to_numpy())
    log.info("Generated %d-day forecast.", len(future))
    return future


# ---------------------------------------------------------------------------
# Node 6 — Write CSVs + PNG + return metrics
# ---------------------------------------------------------------------------
def write_outputs(
    historical: pd.DataFrame,
    forecast: pd.DataFrame,
    metrics: Dict[str, float],
    config: PipelineConfig,
) -> Dict[str, str]:
    """Persist CSVs and a forecast PNG plot to ``config.output_dir``."""
    out = config.resolved_output_dir()

    hist_path = out / "historical_weather.csv"
    fcst_path = out / "forecast_30d.csv"
    metrics_path = out / "metrics.csv"
    plot_path = out / "forecast_plot.png"

    historical.to_csv(hist_path, index=False)
    forecast.to_csv(fcst_path, index=False)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(historical["date"], historical[TARGET_COL],
            label="Historical mean temp (°C)", color="#1f77b4")
    ax.plot(forecast["date"], forecast["forecast_temp_mean_c"],
            label="30-day forecast (°C)", color="#d62728", linestyle="--")
    ax.axvline(historical["date"].iloc[-1], color="grey", linewidth=0.8, linestyle=":")
    ax.set_title("Daily Mean Temperature — History & 30-day Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    paths = {
        "historical_csv": str(hist_path),
        "forecast_csv": str(fcst_path),
        "metrics_csv": str(metrics_path),
        "plot_png": str(plot_path),
    }
    log.info("Wrote outputs: %s", paths)
    return paths


def print_metrics(metrics: Dict[str, float]) -> None:
    """Pretty-print metrics to the console (side-effect only)."""
    print("\n=== Model metrics ===")
    for k in ("n_train", "n_test", "train_mae", "train_rmse", "train_r2",
              "test_mae", "test_rmse", "test_r2"):
        if k in metrics:
            v = metrics[k]
            if isinstance(v, float):
                print(f"  {k:>10s}: {v:8.4f}")
            else:
                print(f"  {k:>10s}: {v}")
    print("=====================\n")
