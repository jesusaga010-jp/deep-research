"""Common agent output and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from frugal_dr.parsing import extract_citations, extract_final_answer


@dataclass
class AgentOutput:
    """What every system returns.

    ``evidence`` maps cited IDs to ``{"url", "title", "text"}``. The text is needed to judge
    citations but is third-party content, so it is written only to the private trace.
    """

    report: str
    final_answer: str
    evidence: dict[str, dict[str, str]] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_report(
        cls, report: str, evidence: dict[str, dict[str, str]], **kw: Any
    ) -> AgentOutput:
        cited = {e: evidence[e] for e in extract_citations(report) if e in evidence}
        return cls(report=report, final_answer=extract_final_answer(report), evidence=cited, **kw)


def format_evidence(items: list[tuple[str, str, str]], max_chars: int = 1500) -> str:
    """Render ``(id, title, text)`` triples for a prompt."""
    return "\n\n".join(f"[{eid}] ({title})\n{text[:max_chars]}" for eid, title, text in items)
