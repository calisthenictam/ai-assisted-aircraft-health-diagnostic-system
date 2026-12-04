"""Shared LangGraph state for an investigation."""
from __future__ import annotations

from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):
    engine_id: int
    cycle: int | None
    use_llm: bool
    event: dict[str, Any]           # Monitoring Agent
    diagnosis: dict[str, Any]       # Diagnostic Investigation Agent
    knowledge: dict[str, Any]       # Technical Knowledge Agent
    verification: dict[str, Any]    # Verification Agent
    routing: dict[str, Any]         # Department Coordination Agent
    report: dict[str, Any]          # Reporting Agent
    trace: list[dict[str, Any]]     # audit trail of agent steps
    errors: list[str]
