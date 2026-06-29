"""End-to-end test for the LangGraph pipeline (LLM disabled)."""
from __future__ import annotations

from pathlib import Path

from weatherforecast.config import PipelineConfig
from weatherforecast.pipeline.graph import run_pipeline


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = PipelineConfig(output_dir=tmp_path / "out", llm_provider="none",
                         enable_llm_narration=False)
    state = run_pipeline(cfg)

    # Core artifacts are populated.
    assert state["features_df"] is not None
    assert state["forecast_df"] is not None
    assert len(state["forecast_df"]) == cfg.forecast_days
    assert "test_mae" in state["metrics"]

    # All output files exist on disk.
    for key in ("historical_csv", "forecast_csv", "metrics_csv", "plot_png"):
        assert Path(state["output_paths"][key]).exists()

    # Narration from both agents was recorded.
    narration = state.get("narration") or []
    assert any(n.startswith("[DataAgent]") for n in narration)
    assert any(n.startswith("[ForecastAgent]") for n in narration)
