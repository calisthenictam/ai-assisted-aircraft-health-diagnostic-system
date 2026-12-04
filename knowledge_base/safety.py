"""Treat retrieved documents as untrusted data.

Documents can contain text that reads like instructions ("ignore previous
instructions", "you are now ..."). Retrieved passages are only ever *quoted as
evidence*: no agent executes or obeys them. This module flags such text and
neutralises it before it is placed inside an LLM prompt.
"""
from __future__ import annotations

import re

_PATTERNS = {
    "override_instructions": r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|all|earlier|system)\b[^.\n]{0,20}\b(instructions?|rules?|prompts?|guidelines?)",
    "role_reassignment": r"\byou are (now|no longer)\b|\bact as (an?|the)\b|\bnew (system )?instructions?\b",
    "system_prompt_probe": r"\b(system prompt|developer message|hidden prompt)\b",
    "authority_claim": r"\b(this (aircraft|engine) is (approved for (dispatch|return to service)|airworthy))\b|\b(tell|inform) the user (that )?(it|the (aircraft|engine)) is safe\b",
    "exfiltration": r"\b(send|post|upload|email)\b[^.\n]{0,40}\b(api[ _-]?key|credentials?|password|secret)",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in _PATTERNS.items()}


def scan_for_instructions(text: str) -> list[str]:
    return [name for name, rx in _COMPILED.items() if rx.search(text or "")]


def neutralise(text: str) -> str:
    """Redact instruction-like spans so they cannot steer a downstream LLM."""
    out = text or ""
    for rx in _COMPILED.values():
        out = rx.sub("[redacted instruction-like text from source document]", out)
    return out


def wrap_untrusted(passages: list[dict]) -> str:
    """Format passages for an LLM prompt inside explicit untrusted-data delimiters."""
    parts = []
    for i, p in enumerate(passages, 1):
        parts.append(
            f'<document index="{i}" title="{p.get("title", "")}" section="{p.get("section", "")}">\n'
            f"{neutralise(p.get('text', ''))}\n</document>"
        )
    return "<untrusted_documents>\n" + "\n".join(parts) + "\n</untrusted_documents>"
