"""CLI entry point: ``python -m weatherforecast``."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import PipelineConfig
from .pipeline.graph import run_pipeline

# Ensure non-ASCII characters in narration don't blow up on cp1252 consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weatherforecast",
        description="Run the 2-agent LangGraph weather forecasting pipeline.",
    )
    p.add_argument("--provider", choices=("openai", "gemini", "none"),
                   default=None, help="LLM provider for agent narration.")
    p.add_argument("--history-days", type=int, default=None,
                   help="Number of synthetic history days (default 180).")
    p.add_argument("--forecast-days", type=int, default=None,
                   help="Number of forecast days (default 30).")
    p.add_argument("--seed", type=int, default=None, help="RNG seed.")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Directory for CSVs and PNG (default ./outputs).")
    p.add_argument("--openai-model", default=None)
    p.add_argument("--gemini-model", default=None)
    p.add_argument("--no-narration", action="store_true",
                   help="Disable LLM narration even if a provider is set.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = PipelineConfig.from_env()
    if args.provider is not None:
        cfg.llm_provider = args.provider  # type: ignore[assignment]
    if args.history_days is not None:
        cfg.history_days = args.history_days
    if args.forecast_days is not None:
        cfg.forecast_days = args.forecast_days
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.openai_model is not None:
        cfg.openai_model = args.openai_model
    if args.gemini_model is not None:
        cfg.gemini_model = args.gemini_model
    if args.no_narration:
        cfg.enable_llm_narration = False

    run_pipeline(cfg)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
