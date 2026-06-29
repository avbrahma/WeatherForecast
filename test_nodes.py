"""Unit tests for deterministic pipeline nodes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from weatherforecast.config import PipelineConfig
from weatherforecast.pipeline.nodes import (
    FEATURE_COLS,
    TARGET_COL,
    clean_data,
    engineer_features,
    forecast_future,
    generate_synthetic_weather,
    train_model,
    write_outputs,
)


@pytest.fixture()
def cfg(tmp_path) -> PipelineConfig:
    return PipelineConfig(output_dir=tmp_path / "out")


def test_generate_is_deterministic(cfg):
    a = generate_synthetic_weather(cfg)
    b = generate_synthetic_weather(cfg)
    assert len(a) == cfg.history_days
    pd.testing.assert_frame_equal(a, b)


def test_generate_has_expected_columns(cfg):
    df = generate_synthetic_weather(cfg)
    for col in ("date", "temp_mean_c", "humidity_pct", "precip_mm", "wind_kph"):
        assert col in df.columns


def test_clean_removes_nans_and_out_of_range(cfg):
    raw = generate_synthetic_weather(cfg)
    clean = clean_data(raw)
    numeric = clean.drop(columns=["date"])
    assert numeric.isna().sum().sum() == 0
    assert clean["humidity_pct"].between(0, 100).all()
    assert (clean["precip_mm"] >= 0).all()
    assert (clean["temp_min_c"] <= clean["temp_mean_c"]).all()
    assert (clean["temp_max_c"] >= clean["temp_mean_c"]).all()


def test_engineer_features_adds_seasonal_columns(cfg):
    df = engineer_features(clean_data(generate_synthetic_weather(cfg)))
    for col in FEATURE_COLS:
        assert col in df.columns
    assert df["sin_doy"].between(-1.0, 1.0).all()
    assert df["cos_doy"].between(-1.0, 1.0).all()


def test_train_model_returns_reasonable_metrics(cfg):
    features = engineer_features(clean_data(generate_synthetic_weather(cfg)))
    result = train_model(features, cfg)
    assert result.metrics["n_train"] == cfg.history_days - cfg.test_size_days
    assert result.metrics["n_test"] == cfg.test_size_days
    # Linear model on strong seasonal signal should explain most variance.
    assert result.metrics["train_r2"] > 0.7
    assert result.metrics["test_mae"] < 5.0


def test_forecast_future_length_and_columns(cfg):
    features = engineer_features(clean_data(generate_synthetic_weather(cfg)))
    result = train_model(features, cfg)
    forecast = forecast_future(result.model, features, cfg)
    assert len(forecast) == cfg.forecast_days
    assert "forecast_temp_mean_c" in forecast.columns
    # Forecast starts the day AFTER last historical date.
    assert (forecast["date"].iloc[0]
            == features["date"].iloc[-1] + pd.Timedelta(days=1))


def test_write_outputs_creates_files(cfg):
    features = engineer_features(clean_data(generate_synthetic_weather(cfg)))
    result = train_model(features, cfg)
    forecast = forecast_future(result.model, features, cfg)
    paths = write_outputs(features, forecast, result.metrics, cfg)
    for key in ("historical_csv", "forecast_csv", "metrics_csv", "plot_png"):
        assert key in paths
        from pathlib import Path
        assert Path(paths[key]).exists()


def test_pipeline_is_end_to_end_deterministic(cfg):
    """Two full runs with the same config must produce identical numbers."""
    def _run():
        f = engineer_features(clean_data(generate_synthetic_weather(cfg)))
        r = train_model(f, cfg)
        fc = forecast_future(r.model, f, cfg)
        return r.metrics, fc

    m1, fc1 = _run()
    m2, fc2 = _run()
    assert m1 == m2
    pd.testing.assert_frame_equal(fc1, fc2)
