"""Agent 1 — Data agent.

Responsibility: produce a clean, feature-engineered weather dataset for
the forecasting agent. The agent narrates around the deterministic
node functions but never alters their output.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from ..pipeline.nodes import (
    clean_data,
    engineer_features,
    generate_synthetic_weather,
)
from ._common import append_narration, narrate

log = logging.getLogger(__name__)


def data_agent_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """LangGraph node: generate → clean → engineer features."""
    config = state["config"]
    llm = state.get("_llm")

    raw = generate_synthetic_weather(config)
    clean = clean_data(raw)
    features = engineer_features(clean)

    summary = (
        f"DataAgent prepared {len(features)} daily rows "
        f"({features['date'].min().date()} → {features['date'].max().date()}); "
        f"mean temp ≈ {features['temp_mean_c'].mean():.2f}°C, "
        f"range [{features['temp_mean_c'].min():.2f}, {features['temp_mean_c'].max():.2f}]°C."
    )
    narration = narrate(
        llm,
        system="You are DataAgent in a weather forecasting pipeline. "
               "Reply in a single concise sentence.",
        user=f"Confirm dataset preparation: {summary}",
        fallback=summary,
    )

    return {
        "raw_df": raw,
        "clean_df": clean,
        "features_df": features,
        "narration": append_narration(state, f"[DataAgent] {narration}"),
    }
