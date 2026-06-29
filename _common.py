"""Shared helpers used by both agents."""
from __future__ import annotations

import logging
from typing import Any, List, Optional

log = logging.getLogger(__name__)


def narrate(llm: Optional[Any], system: str, user: str, fallback: str) -> str:
    """Best-effort LLM narration.

    Returns ``fallback`` if no LLM is configured or the call fails. The
    return value is informational only — it never feeds back into the
    deterministic pipeline.
    """
    if llm is None:
        return fallback
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        response = llm.invoke([SystemMessage(content=system),
                               HumanMessage(content=user)])
        text = getattr(response, "content", None) or str(response)
        return str(text).strip()
    except Exception as exc:  # noqa: BLE001 - narration must never break pipeline
        log.warning("LLM narration failed (%s); using fallback.", exc)
        return fallback


def append_narration(state: dict, message: str) -> List[str]:
    existing: List[str] = list(state.get("narration") or [])
    existing.append(message)
    return existing
