"""Configuration dataclass for the pipeline and LLM provider selection."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

LLMProvider = Literal["openai", "gemini", "none"]


@dataclass
class PipelineConfig:
    """Runtime configuration for the weather forecasting pipeline."""

    # Data generation
    history_days: int = 180
    forecast_days: int = 30
    seed: int = 42
    start_date: str = "2024-01-01"  # deterministic anchor

    # Model
    test_size_days: int = 30  # last N days reserved for evaluation

    # I/O
    output_dir: Path = field(default_factory=lambda: Path("outputs"))

    # LLM
    llm_provider: LLMProvider = "none"  # "openai" | "gemini" | "none"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-1.5-flash"
    llm_temperature: float = 0.0  # deterministic narration when supported

    # Toggle: agents may call LLM for narration only (never affects nodes)
    enable_llm_narration: bool = True

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Build a config using environment variables where present."""
        provider = os.getenv("WEATHER_LLM_PROVIDER", "none").lower()
        if provider not in ("openai", "gemini", "none"):
            provider = "none"
        return cls(
            llm_provider=provider,  # type: ignore[arg-type]
            openai_model=os.getenv("WEATHER_OPENAI_MODEL", "gpt-4o-mini"),
            gemini_model=os.getenv("WEATHER_GEMINI_MODEL", "gemini-1.5-flash"),
            output_dir=Path(os.getenv("WEATHER_OUTPUT_DIR", "outputs")),
        )

    def resolved_output_dir(self) -> Path:
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
