# weatherforecast

A self-contained Python package that runs a **LangGraph** pipeline driven by
**two LangChain agents** to produce a 30-day daily mean-temperature forecast
from 180 days of synthetic weather data. Every pipeline node is a
**deterministic** Python function — agents only add narration around the
data work.

## Architecture

```
                 ┌──────────────┐        ┌──────────────────┐
START  ──────►   │  DataAgent   │ ─────► │  ForecastAgent   │ ─────► END
                 └──────────────┘        └──────────────────┘
                  • generate (180d)         • train LinearRegression
                  • clean                   • forecast next 30 days
                  • engineer features       • write CSVs + PNG + metrics
```

* **DataAgent** (`agents/data_agent.py`) — generates synthetic daily weather,
  cleans it (NaN interpolation, plausibility clipping, dtype enforcement),
  and engineers annual + semi-annual seasonal sin/cos features.
* **ForecastAgent** (`agents/forecast_agent.py`) — trains a scikit-learn
  `LinearRegression` on all but the last 30 days, predicts the held-out
  window for metrics, then forecasts the next 30 days and writes outputs.

Both agents are LangGraph nodes that may optionally call an LLM for a
one-sentence narration. The LLM **never** influences the numbers.

## LLM provider — OpenAI or Gemini

The LLM is chosen via `PipelineConfig.llm_provider` or the
`WEATHER_LLM_PROVIDER` env var.

| Provider | Env var          | Default model       |
|----------|------------------|---------------------|
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini`       |
| `gemini` | `GOOGLE_API_KEY` | `gemini-1.5-flash`  |
| `none`   | —                | no LLM, deterministic narration only |

If the chosen provider's SDK or API key is missing, the pipeline gracefully
falls back to a deterministic text summary so it always runs.

## Quickstart

```powershell
# from the directory that CONTAINS the weatherforecast/ folder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r weatherforecast\requirements.txt

# Run end-to-end (no LLM, fully offline & deterministic)
python -m weatherforecast --provider none

# Run with OpenAI narration
$env:OPENAI_API_KEY = "sk-..."
python -m weatherforecast --provider openai

# Run with Gemini narration
$env:GOOGLE_API_KEY = "..."
python -m weatherforecast --provider gemini
```

### CLI options

```
--provider {openai,gemini,none}   LLM provider for agent narration
--history-days INT                Number of synthetic history days (default 180)
--forecast-days INT               Number of forecast days   (default 30)
--seed INT                        RNG seed                  (default 42)
--output-dir PATH                 Output directory          (default ./outputs)
--openai-model NAME               Override OpenAI model
--gemini-model NAME               Override Gemini model
--no-narration                    Disable LLM narration even if a provider is set
-v / --verbose                    Verbose logging
```

## Outputs

Written to `--output-dir` (default `./outputs/`):

| File                      | Contents                                            |
|---------------------------|-----------------------------------------------------|
| `historical_weather.csv`  | 180 days of cleaned + feature-engineered data       |
| `forecast_30d.csv`        | 30 daily forecast rows with `forecast_temp_mean_c`  |
| `metrics.csv`             | Train/test MAE, RMSE, R²                            |
| `forecast_plot.png`       | History + 30-day forecast plot                      |

Console metrics are also printed at the end of every run.

## Programmatic use

```python
from weatherforecast import PipelineConfig, run_pipeline

cfg = PipelineConfig(history_days=180, forecast_days=30,
                     llm_provider="none", seed=42)
state = run_pipeline(cfg)

print(state["metrics"])           # dict
print(state["forecast_df"].head())
print(state["output_paths"])      # written file paths
```

## Tests

```powershell
pip install -r weatherforecast\requirements.txt
pytest weatherforecast\tests -q
```

Tests cover:
* determinism of the synthetic generator
* cleaning invariants (no NaNs, plausibility, min ≤ mean ≤ max)
* presence of all seasonal features
* metrics quality on the synthetic signal (`train_r2 > 0.7`, `test_mae < 5°C`)
* forecast length and start-date contract
* output files are written
* full LangGraph end-to-end produces both agents' narration

## Determinism contract

* `numpy.random.default_rng(seed)` is the only entropy source.
* No wall-clock or network calls in any node.
* `start_date` is fixed in config (default `2024-01-01`).
* LLM narration is best-effort and never feeds back into the data flow.

## Project layout

```
weatherforecast/
├── __init__.py
├── __main__.py
├── config.py
├── llm.py
├── requirements.txt
├── README.md
├── agents/
│   ├── __init__.py
│   ├── _common.py
│   ├── data_agent.py
│   └── forecast_agent.py
├── pipeline/
│   ├── __init__.py
│   ├── graph.py
│   └── nodes.py
└── tests/
    ├── __init__.py
    ├── test_nodes.py
    └── test_pipeline.py
```
