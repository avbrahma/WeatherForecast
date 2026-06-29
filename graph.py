"""LangGraph wiring: orchestrates the two agents over deterministic nodes.

Graph topology::

    START → data_agent → forecast_agent → END

* ``data_agent`` runs: generate → clean → engineer_features
* ``forecast_agent`` runs: train → forecast → write_outputs
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from ..agents.data_agent import data_agent_node
from ..agents.forecast_agent import forecast_agent_node
from ..config import PipelineConfig
from ..llm import build_llm
from .nodes import print_metrics

log = logging.getLogger(__name__)


class WeatherState(TypedDict, total=False):
    """Shared state flowing through the LangGraph pipeline."""
    config: PipelineConfig
    raw_df: Any            # pd.DataFrame
    clean_df: Any          # pd.DataFrame
    features_df: Any       # pd.DataFrame
    model: Any             # sklearn LinearRegression
    metrics: Dict[str, float]
    forecast_df: Any       # pd.DataFrame
    output_paths: Dict[str, str]
    narration: List[str]   # LLM commentary (informational only)


def build_graph():
    """Compile and return the LangGraph application."""
    graph = StateGraph(WeatherState)
    graph.add_node("data_agent", data_agent_node)
    graph.add_node("forecast_agent", forecast_agent_node)
    graph.add_edge(START, "data_agent")
    graph.add_edge("data_agent", "forecast_agent")
    graph.add_edge("forecast_agent", END)
    return graph.compile()


def run_pipeline(config: Optional[PipelineConfig] = None) -> WeatherState:
    """Build the graph, run it end-to-end and print metrics."""
    cfg = config or PipelineConfig()
    llm = build_llm(cfg)

    initial: WeatherState = {
        "config": cfg,
        "narration": [],
    }
    # Attach the (possibly None) LLM via a dedicated key the agents read.
    initial["_llm"] = llm  # type: ignore[typeddict-unknown-key]

    app = build_graph()
    final_state: WeatherState = app.invoke(initial)  # type: ignore[assignment]

    if final_state.get("metrics"):
        print_metrics(final_state["metrics"])

    print("Outputs:")
    for k, v in (final_state.get("output_paths") or {}).items():
        print(f"  {k:>15s}: {v}")

    if final_state.get("narration"):
        print("\nAgent narration:")
        for line in final_state["narration"]:
            print(f"  - {line}")

    return final_state
