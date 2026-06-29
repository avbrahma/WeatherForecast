"""Agent 2 — Forecast agent.

Responsibility: consume the features prepared by DataAgent, train a
LinearRegression, produce a 30-day forecast, write outputs, and return
metrics. Narrates a short forecast summary via the configured LLM.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from ..pipeline.nodes import (
    forecast_future,
    train_model,
    write_outputs,
)
from ._common import append_narration, narrate

log = logging.getLogger(__name__)


def forecast_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """LangGraph node: train → forecast → write outputs."""
    config = state["config"]
    llm = state.get("_llm")
    features = state["features_df"]

    train_result = train_model(features, config)
    forecast = forecast_future(train_result.model, features, config)
    paths = write_outputs(features, forecast, train_result.metrics, config)

    f_min = float(forecast["forecast_temp_mean_c"].min())
    f_max = float(forecast["forecast_temp_mean_c"].max())
    f_mean = float(forecast["forecast_temp_mean_c"].mean())
    summary = (
        f"ForecastAgent produced a {len(forecast)}-day forecast: "
        f"mean ≈ {f_mean:.2f}°C, range [{f_min:.2f}, {f_max:.2f}]°C. "
        f"Test MAE={train_result.metrics['test_mae']:.3f}, "
        f"R²={train_result.metrics['test_r2']:.3f}."
    )
    narration = narrate(
        llm,
        system="You are ForecastAgent in a weather pipeline. "
               "Reply in a single concise sentence summarising the forecast.",
        user=summary,
        fallback=summary,
    )

    return {
        "model": train_result.model,
        "metrics": train_result.metrics,
        "forecast_df": forecast,
        "output_paths": paths,
        "narration": append_narration(state, f"[ForecastAgent] {narration}"),
    }
