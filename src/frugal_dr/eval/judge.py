"""LLM judges (GLM-5.3-Flash, fixed rubric): answer correctness and citation support."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from frugal_dr.config import FAST_MODEL
from frugal_dr.llm import LLMClient
from frugal_dr.parsing import split_cited_claims

ACCURACY_RUBRIC = """You grade answers to a question against a reference (gold) answer.

Question: {question}
Gold answer: {gold}
Predicted final answer: {pred}
Full predicted response (context): {response}

Rubric (apply strictly, in order):
1. CORRECT if the predicted final answer states the same entity, number, date or fact as the \
gold answer. Ignore wording, formatting, capitalisation, articles, extra middle names or extra \
correct detail.
2. Numbers must match to the precision of the gold answer; units and rounding conventions \
stated in the question must be respected.
3. INCORRECT if the prediction gives a different answer, hedges between several candidates, \
says it cannot answer, or only partly matches a multi-part gold answer.
4. Judge only the final answer; the reasoning does not need to be correct.

Return ONLY JSON: {{"rationale": "<one sentence>", "correct": true|false}}"""

CITATION_RUBRIC = """For each numbered claim, decide whether the cited evidence supports it.

{items}

Labels: "supported" = the cited evidence states or directly implies the claim; "partial" = \
supports only part of it; "unsupported" = does not support it (or evidence missing).
Return ONLY JSON: {{"verdicts": [{{"n": 1, "label": "supported|partial|unsupported"}}, ...]}}"""


class AccuracyVerdict(BaseModel):
    rationale: str = ""
    correct: bool = False


class _V(BaseModel):
    n: int
    label: Literal["supported", "partial", "unsupported"] = "unsupported"


class CitationVerdicts(BaseModel):
    verdicts: list[_V] = Field(default_factory=list)


def judge_accuracy(llm: LLMClient, question: str, gold: str, pred: str, response: str) -> dict:
    if not pred.strip():
        return {"correct": False, "rationale": "empty prediction"}
    v = llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": ACCURACY_RUBRIC.format(
                    question=question, gold=gold, pred=pred, response=response[-2500:]
                ),
            }
        ],
        AccuracyVerdict,
        max_tokens=300,
    )
    return {"correct": v.correct, "rationale": v.rationale}


def judge_citations(
    llm: LLMClient, report: str, evidence: dict[str, dict[str, str]], max_claims: int = 12
) -> list[dict]:
    """One verdict per cited claim of the report; missing evidence counts as unsupported."""
    claims = split_cited_claims(report)[:max_claims]
    if not claims:
        return []
    blocks = []
    for n, (claim, ids) in enumerate(claims, 1):
        ev = "\n".join(
            f"  [{e}] {evidence[e]['text'][:1500]}" if e in evidence else f"  [{e}] (missing)"
            for e in ids
        )
        blocks.append(f"Claim {n}: {claim}\nCited evidence:\n{ev}")
    v = llm.chat_json(
        FAST_MODEL,
        [{"role": "user", "content": CITATION_RUBRIC.format(items="\n\n".join(blocks))}],
        CitationVerdicts,
        max_tokens=200 + 60 * len(claims),
    )
    labels = {x.n: x.label for x in v.verdicts}
    return [
        {"claim": c, "ids": ids, "label": labels.get(n, "unsupported")}
        for n, (c, ids) in enumerate(claims, 1)
    ]
