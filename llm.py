"""LLM factory: returns a LangChain chat model for OpenAI or Gemini.

If the requested provider is unavailable (missing key or missing package),
returns ``None`` so callers can gracefully skip narration.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

from .config import PipelineConfig

log = logging.getLogger(__name__)


def build_llm(config: PipelineConfig) -> Optional[Any]:
    """Construct a LangChain chat model based on config.llm_provider.

    Returns None when narration is disabled, provider is 'none', the
    required SDK is not installed, or no API key is configured.
    """
    if not config.enable_llm_narration or config.llm_provider == "none":
        return None

    provider = config.llm_provider

    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            log.warning("OPENAI_API_KEY not set; skipping OpenAI narration.")
            return None
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            log.warning("langchain-openai not installed; skipping narration.")
            return None
        return ChatOpenAI(
            model=config.openai_model,
            temperature=config.llm_temperature,
        )

    if provider == "gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            log.warning("GOOGLE_API_KEY not set; skipping Gemini narration.")
            return None
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            log.warning("langchain-google-genai not installed; skipping.")
            return None
        return ChatGoogleGenerativeAI(
            model=config.gemini_model,
            temperature=config.llm_temperature,
        )

    log.warning("Unknown LLM provider %r; skipping narration.", provider)
    return None
