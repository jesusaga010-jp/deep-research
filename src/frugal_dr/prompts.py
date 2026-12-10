"""Prompt templates. All research happens in English."""

from __future__ import annotations

QUESTION_TYPES = ["factual", "comparative", "causal", "overview", "decision", "prospective"]
GENRES = [
    "natural_sciences_health",
    "technology_ai_engineering",
    "economics_business",
    "social_sciences_policy",
    "law_regulation",
    "humanities_history",
    "current_affairs_products",
]

PLAN = """You are the planner of a research agent that follows Descartes' method: doubt anything \
without a source, split hard problems into simple parts, solve them from simple to complex, and \
check that nothing is missing.

Question: {question}

Do the following and return ONLY a JSON object:
1. "qtype": one of {qtypes}.
2. "genre": the topic genre, one of {genres}.
3. "readings": 2-3 distinct interpretations of what the question is really asking (short strings).
4. "chosen_reading": index (0-based) of the most plausible reading.
5. "simple": true only if ONE web search can answer the question directly (single fact, no hops).
6. "subquestions": an ordered list (max {max_sub}) of atomic, independently searchable \
sub-questions whose answers together answer the question. Each item: {{"id": "S1", "question": \
"...", "depends_on": ["S0", ...]}}. A dependent sub-question may refer to an earlier answer as \
{{S1}}. Put pure factual look-ups first and reasoning/computation steps last (logical order). Do \
NOT create sub-questions that only do arithmetic or comparison: those are done by the writer. If \
"simple" is true, give exactly one sub-question equal to the question.
"""

QUERIES = """You write web search queries for one research sub-question.

Main question (context only): {question}
Sub-question: {subquestion}
Facts already established:
{facts}
Queries already tried (do NOT repeat them): {blocklist}
{feedback}
Return ONLY JSON: {{"objective": "<one sentence: what the searched pages must contain>", \
"queries": ["<3-8 word keyword query>", "<alternative phrasing>"]}}. Substitute established facts \
into the queries (e.g. use the person's name, not "the author")."""

SELECT = """Pick the search results most likely to contain the answer to the sub-question.

Sub-question: {subquestion}

Results:
{results}

Return ONLY JSON: {{"selected": [<result numbers, best first, at most {n}>]}}. Prefer \
authoritative, specific pages (encyclopedias, official sites, primary sources)."""

EXTRACT = """You extract evidence to answer one sub-question. Use ONLY the evidence below; never \
use prior knowledge.

Sub-question: {subquestion}
Facts already established:
{facts}

Evidence:
{evidence}

Return ONLY JSON:
{{"status": "answered" | "partial" | "no_candidate",
  "answer": "<concise answer, or empty if no_candidate>",
  "quotes": [{{"id": "E<n>", "quote": "<exact verbatim span copied from that evidence>"}}],
  "confidence": <0.0-1.0>,
  "missing": "<what information is still missing, if any>"}}
Quotes must be copied character-for-character from the evidence (short spans, <= 40 words)."""

CONFIRM_ATOM = """Does the stored answer fully answer the new sub-question?
New sub-question: {new}
Stored sub-question: {old}
Stored answer: {answer}
Return ONLY JSON: {{"same": true|false}}"""

WRITE = """Answer the question using ONLY the verified findings and evidence below.

Question: {question}
Interpretation used: {reading}

Verified findings (sub-question -> answer [evidence]):
{atoms}

Evidence:
{evidence}

Instructions:
- Reason step by step from the findings, in logical order, in at most 6 short sentences.
- Cite evidence IDs in square brackets after each factual sentence, e.g. [E3] or [E3, E7]. Cite \
only IDs listed above. Do not cite for pure arithmetic.
- If the evidence is incomplete or conflicting, still commit to the single most likely answer \
(you may use general knowledge to bridge small gaps) and state the uncertainty in one sentence. \
Never answer only "cannot be determined".
- End with one line exactly: "Answer: <short final answer>"."""

VERIFY = """You are a strict verifier from a different model family than the writer.

Question: {question}
Draft answer:
{draft}

Verified findings:
{atoms}

Check: (1) does the draft answer exactly what was asked (all constraints, units, dates, "as of" \
conditions)? (2) is every step supported by the findings? (3) is the arithmetic/logic correct?
Return ONLY JSON: {{"complete": true|false, "problems": "<short>", \
"missing_subquestions": ["<at most 2 new searchable sub-questions needed>"]}}"""

CLOSED_BOOK = """Answer the question from your own knowledge.

Question: {question}

Think briefly, then end with one line exactly: "Answer: <short final answer>"."""

RAG = """Answer the question using the search results below.

Question: {question}

Search results:
{evidence}

Cite evidence IDs in square brackets after each factual sentence, e.g. [E2]. Keep it under 6 \
sentences. End with one line exactly: "Answer: <short final answer>"."""
