"""Parsing of LLM outputs: JSON extraction, citations and final answers."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CITE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
_ANSWER_INLINE = re.compile(r"(?:final\s+)?answer\s*\**\s*:\s*\**\s*([^\n]+)", re.IGNORECASE)
_ANSWER = re.compile(r"^\s*\**\s*(?:final\s+)?answer\s*\**\s*:\s*\**\s*(.+?)\s*$", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in ``text`` (tolerates code fences and prose).

    Raises ValueError when nothing parseable is found.
    """
    if text is None:
        raise ValueError("empty output")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            if start == -1:
                continue
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(cand[start : i + 1])
                        except json.JSONDecodeError:
                            break
    raise ValueError(f"no JSON found in output: {text[:200]!r}")


def extract_citations(text: str) -> list[str]:
    """Evidence IDs cited as ``[E3]`` or ``[E3, E7]``, in order of first appearance."""
    seen: list[str] = []
    for m in _CITE.finditer(text or ""):
        for part in m.group(1).split(","):
            eid = part.strip()
            if eid not in seen:
                seen.append(eid)
    return seen


def split_cited_claims(text: str) -> list[tuple[str, list[str]]]:
    """Split a report into sentences and return those carrying citations with their IDs."""
    body = "\n".join(line for line in (text or "").splitlines() if not _ANSWER.match(line))
    body = _ANSWER_INLINE.sub("", body)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+", body)
    claims: list[tuple[str, list[str]]] = []
    for raw in sentences:
        s = raw.strip()
        ids = extract_citations(s)
        if not ids or s.startswith("[E"):
            continue
        claim = re.sub(r"\s+", " ", _CITE.sub("", s)).strip()
        claim = re.sub(r"\s+([.,;:!?])", r"\1", claim)
        claims.append((claim, ids))
    return claims


def extract_final_answer(text: str) -> str:
    """The short answer on a line ``Answer: ...`` (last occurrence); else the last non-empty line."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    for line in reversed(lines):
        m = _ANSWER.match(line)
        if m:
            return _CITE.sub("", m.group(1)).strip().strip("*").strip()
    inline = list(_ANSWER_INLINE.finditer(text or ""))
    if inline:
        return _CITE.sub("", inline[-1].group(1)).strip().strip("*").strip()
    return _CITE.sub("", lines[-1]).strip() if lines else ""
