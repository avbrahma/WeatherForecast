"""Streamlit UI for the weatherforecast pipeline.

Run from the directory that CONTAINS the ``weatherforecast/`` folder::

    streamlit run weatherforecast/ui.py

Features
--------
* Sidebar controls: LLM provider, history days, seed, output directory.
* One-click pipeline run (uses the same deterministic LangGraph + agents).
* 7-day and 30-day forecast tables.
* Interactive line chart of history + forecast.
* Model metrics (train/test MAE, RMSE, R^2).
* Downloads for the generated CSVs and PNG.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable regardless of where streamlit is launched from.
_PKG_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PKG_DIR.parent
for _p in (_PROJECT_ROOT, _PKG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from weatherforecast.config import PipelineConfig  # noqa: E402
from weatherforecast.pipeline.graph import run_pipeline  # noqa: E402


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Forecast — LangGraph + LangChain",
    page_icon="🌤️",
    layout="wide",
)
st.title("🌤️ Weather Forecast")
st.caption("LangGraph pipeline · DataAgent → ForecastAgent · scikit-learn LinearRegression")


# ---------------------------------------------------------------------------
# Sidebar — pipeline configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    provider = st.selectbox(
        "LLM provider (narration only)",
        options=("none", "openai", "gemini"),
        index=0,
        help="LLM is used only for one-sentence agent narration. "
             "The numeric forecast is fully deterministic.",
    )

    history_days = st.slider("Historical days (synthetic)", 90, 365, 180, step=10)
    forecast_days_total = st.slider("Total forecast horizon (days)", 7, 60, 30, step=1)
    seed = st.number_input("Random seed", value=42, step=1)
    output_dir = st.text_input(
        "Output directory",
        value=str((_PKG_DIR / "outputs").resolve()),
    )

    if provider == "openai":
        st.info("Set the **OPENAI_API_KEY** env var before launching Streamlit.")
    elif provider == "gemini":
        st.info("Set the **GOOGLE_API_KEY** env var before launching Streamlit.")

    run_clicked = st.button("▶️ Run pipeline", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Pipeline runner (cached so repeated UI interactions are instant)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _run_pipeline_cached(
    provider: str,
    history_days: int,
    forecast_days_total: int,
    seed: int,
    output_dir: str,
):
    cfg = PipelineConfig(
        history_days=history_days,
        forecast_days=forecast_days_total,
        seed=int(seed),
        output_dir=Path(output_dir),
        llm_provider=provider,  # type: ignore[arg-type]
        enable_llm_narration=(provider != "none"),
    )
    state = run_pipeline(cfg)
    # Return only picklable parts (drop the sklearn model + LLM handle).
    return {
        "features_df": state["features_df"],
        "forecast_df": state["forecast_df"],
        "metrics": state["metrics"],
        "output_paths": state["output_paths"],
        "narration": state.get("narration") or [],
    }


# ---------------------------------------------------------------------------
# Persist last successful run across reruns
# ---------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state["result"] = None

if run_clicked:
    with st.spinner("Running LangGraph pipeline…"):
        try:
            st.session_state["result"] = _run_pipeline_cached(
                provider=provider,
                history_days=history_days,
                forecast_days_total=forecast_days_total,
                seed=seed,
                output_dir=output_dir,
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Pipeline failed: {exc}")
            st.exception(exc)

result = st.session_state["result"]

if result is None:
    st.info("Configure options in the sidebar and click **Run pipeline** to generate a forecast.")
    st.stop()


# ---------------------------------------------------------------------------
# Unpack results
# ---------------------------------------------------------------------------
features_df: pd.DataFrame = result["features_df"].copy()
forecast_df: pd.DataFrame = result["forecast_df"].copy()
metrics: dict = result["metrics"]
paths: dict = result["output_paths"]
narration: list[str] = result["narration"]

features_df["date"] = pd.to_datetime(features_df["date"])
forecast_df["date"] = pd.to_datetime(forecast_df["date"])

forecast_7 = forecast_df.head(7).copy()
forecast_30 = forecast_df.head(30).copy()


# ---------------------------------------------------------------------------
# Metrics summary row
# ---------------------------------------------------------------------------
st.subheader("📊 Model metrics")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Train R²", f"{metrics.get('train_r2', 0.0):.3f}")
m2.metric("Test MAE (°C)", f"{metrics.get('test_mae', 0.0):.2f}")
m3.metric("Test RMSE (°C)", f"{metrics.get('test_rmse', 0.0):.2f}")
m4.metric("History / Forecast",
          f"{metrics.get('n_train', 0) + metrics.get('n_test', 0)} / {len(forecast_df)}")


# ---------------------------------------------------------------------------
# Forecast tabs
# ---------------------------------------------------------------------------
st.subheader("📅 Forecast")
tab_7, tab_30, tab_history = st.tabs(["Next 7 days", "Next 30 days", "Historical"])


def _format_forecast(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["date", "forecast_temp_mean_c"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d (%a)")
    out["forecast_temp_mean_c"] = out["forecast_temp_mean_c"].round(2)
    out = out.rename(columns={
        "date": "Date",
        "forecast_temp_mean_c": "Mean temp (°C)",
    })
    return out


with tab_7:
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(_format_forecast(forecast_7), hide_index=True, use_container_width=True)
    with c2:
        chart_df = forecast_7.set_index("date")[["forecast_temp_mean_c"]]
        chart_df = chart_df.rename(columns={"forecast_temp_mean_c": "Forecast (°C)"})
        st.line_chart(chart_df, height=320)

with tab_30:
    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(_format_forecast(forecast_30), hide_index=True,
                     use_container_width=True, height=420)
    with c2:
        chart_df = forecast_30.set_index("date")[["forecast_temp_mean_c"]]
        chart_df = chart_df.rename(columns={"forecast_temp_mean_c": "Forecast (°C)"})
        st.line_chart(chart_df, height=420)

with tab_history:
    hist_view = features_df[["date", "temp_mean_c", "temp_min_c", "temp_max_c",
                             "humidity_pct", "precip_mm", "wind_kph"]].copy()
    hist_view["date"] = hist_view["date"].dt.strftime("%Y-%m-%d")
    for col in ("temp_mean_c", "temp_min_c", "temp_max_c",
                "humidity_pct", "precip_mm", "wind_kph"):
        hist_view[col] = hist_view[col].round(2)
    st.dataframe(hist_view, hide_index=True, use_container_width=True, height=420)


# ---------------------------------------------------------------------------
# Combined history + forecast chart
# ---------------------------------------------------------------------------
st.subheader("📈 History + forecast")

hist_part = features_df[["date", "temp_mean_c"]].rename(
    columns={"temp_mean_c": "Historical (°C)"}
).set_index("date")
fcst_part = forecast_df[["date", "forecast_temp_mean_c"]].rename(
    columns={"forecast_temp_mean_c": "Forecast (°C)"}
).set_index("date")
combined = hist_part.join(fcst_part, how="outer").sort_index()
st.line_chart(combined, height=420)

png_path = Path(paths["plot_png"])
if png_path.exists():
    with st.expander("🖼️ View saved matplotlib PNG"):
        st.image(str(png_path), use_container_width=True)


# ---------------------------------------------------------------------------
# Agent narration
# ---------------------------------------------------------------------------
if narration:
    st.subheader("🤖 Agent narration")
    for line in narration:
        st.markdown(f"- {line}")


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
st.subheader("⬇️ Downloads")
d1, d2, d3, d4 = st.columns(4)


def _download_button(col, label: str, key: str, mime: str) -> None:
    p = Path(paths.get(key, ""))
    if not p.exists():
        col.warning(f"{label}: missing")
        return
    col.download_button(
        label=f"⬇️ {label}",
        data=p.read_bytes(),
        file_name=p.name,
        mime=mime,
        use_container_width=True,
    )


_download_button(d1, "Historical CSV", "historical_csv", "text/csv")
_download_button(d2, "Forecast CSV", "forecast_csv", "text/csv")
_download_button(d3, "Metrics CSV", "metrics_csv", "text/csv")
_download_button(d4, "Plot PNG", "plot_png", "image/png")

st.caption(f"Outputs written to: `{Path(output_dir).resolve()}`")
