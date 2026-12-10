"""Proposal B, "Librarian with a living outline", as a LangGraph graph built on A's pieces.

The graph has two parts:

* Context builder: starts from an outline of sections (each one a gap to fill) and runs search
  rounds. Each round turns pages into atomic notes with verified quotes, and every note is added,
  merged into an existing note, or skipped (ADD / UPDATE / NOOP).
* Report writer: never sees the web. It writes each section from the notes and the evidence they
  cite, then a conclusion; a global check may reopen research once.

After every round the outline is updated, and the next queries come from the sections still
incomplete. Rounds stop when every section is complete or the round cap is reached; if a round
finds little that is new, the next round gets a hint to change approach.

Memory layers: (1) sources + evidence, (2) notes + links, (3) outline / index (in graph state).

Ideas from: FS-Researcher (dual-agent split), A-Mem (atomic notes), Mem0 (add / update / skip
operations), WebWeaver (outline optimisation) and DualGraph (outline updates driven by gaps).
"""

from __future__ import annotations

import contextlib
import contextvars
import operator
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from frugal_dr import prompts
from frugal_dr.agents.base import AgentOutput, format_evidence
from frugal_dr.agents.cartesian import ACADEMIC_GENRES, Verdict, quote_supported
from frugal_dr.config import FAST_MODEL, WRITER_MODEL
from frugal_dr.notes import NoteStore
from frugal_dr.runtime import Runtime
from frugal_dr.search.base import SearchError, SearchRequest, SearchResult
from frugal_dr.search.fetch import chunk_text

# ----------------------------------------------------------------------------- prompts

OUTLINE = """You are the librarian of a research agent. Build the initial outline of the research \
needed to answer the question. Each section is one gap of knowledge to fill, phrased as a \
searchable question, in logical order (facts first, then what depends on them).

Question: {question}

Return ONLY JSON: {{"qtype": one of {qtypes}, "genre": one of {genres},
"sections": [{{"id": "S1", "title": "<short>", "question": "<searchable question>"}}]}}
Use at most {max_sections} sections."""

GEN_QUERIES = """Generate web searches to fill the gaps of a research outline.

Question: {question}
Outline (status in brackets):
{outline}
Notes collected so far:
{notes}
Queries already used (do not repeat): {blocklist}
{rethink}
For up to {n} PENDING sections, return ONLY JSON: {{"searches": [{{"section": "S1", \
"objective": "<what the page must contain>", "queries": ["<3-8 words>", "<alternative>"]}}]}}
Use names and facts from the notes instead of vague references."""

EXTRACT_NOTES = """Extract atomic facts relevant to the research question from the evidence. Use \
ONLY the evidence. Each fact must be a self-contained sentence with names and dates resolved.

Question: {question}
Section being researched: {section}

Evidence:
{evidence}

Return ONLY JSON: {{"facts": [{{"fact": "<one sentence>", "keywords": ["k1", "k2"], \
"quotes": [{{"id": "E<n>", "quote": "<exact verbatim span, <= 40 words>"}}]}}]}} with at most \
5 facts, most relevant first. Return an empty list if nothing relevant is present."""

MANAGE = """You manage the note memory of a research agent (Mem0 operations).
For each new fact decide: "ADD" (new information), "UPDATE" (it corrects or completes an \
existing note; give that note's id), or "NOOP" (already known or irrelevant).

{items}

Return ONLY JSON: {{"ops": [{{"fact": <n>, "op": "ADD|UPDATE|NOOP", "note": <note id or null>, \
"merged": "<for UPDATE: the merged note text>"}}]}}"""

UPDATE_OUTLINE = """Update the living outline of the research after a new round of evidence.

Question: {question}
Current outline:
{outline}
Notes (id: content):
{notes}

For each section set "status" to "COMPLETE" if the notes answer its question, else "PENDING". You \
may add up to 2 new sections (expand) if the notes reveal a missing step, rewrite a section \
question to be more specific (restructure), or set "rescoped": true if the evidence shows the \
question is really about something else. Return ONLY JSON: {{"sections": [{{"id": "S1", \
"title": "...", "question": "...", "status": "PENDING|COMPLETE"}}], "rescoped": false, \
"reason": "<short>"}}"""

WRITE_SECTION = """Write one section of a research report using ONLY the notes and evidence.

Question: {question}
Section: {title} - {section_q}

Notes:
{notes}

Evidence:
{evidence}

Write 1-3 sentences that answer the section question. Cite evidence IDs in square brackets \
after each factual sentence, e.g. [E3]. If the notes do not answer it, say so in one sentence."""

FINAL = """Compose the final answer from the report sections.

Question: {question}

Sections:
{sections}

Reason step by step in at most 5 sentences, keeping the evidence citations [E#] of the sentences \
you rely on (do not invent new IDs; arithmetic needs no citation). If something is uncertain, \
commit to the single most likely answer and say what is uncertain. End with one line exactly: \
"Answer: <short final answer>"."""

# --------------------------------------------------------------------------- configuration


@dataclass
class LibrarianConfig:
    max_sections: int = 5
    max_rounds: int = 4
    searches_per_round: int = 3
    pages_per_search: int = 2
    evidence_k: int = 8
    stagnation_novelty: float = 0.2
    reopen_iterations: int = 1
    max_parallel: int = 3
    use_vectors: bool = True


def _cfg(config: RunnableConfig) -> tuple[Runtime, NoteStore, LibrarianConfig]:
    c = config["configurable"]
    return c["runtime"], c["store"], c.get("settings") or LibrarianConfig()


# ------------------------------------------------------------------- structured outputs


class Section(BaseModel):
    id: str
    title: str = ""
    question: str = ""
    status: Literal["PENDING", "IN_PROGRESS", "COMPLETE"] = "PENDING"


class Outline(BaseModel):
    qtype: str = "factual"
    genre: str = "humanities_history"
    sections: list[Section] = Field(default_factory=list)


class OutlineUpdate(BaseModel):
    sections: list[Section] = Field(default_factory=list)
    rescoped: bool = False
    reason: str = ""


class SearchSpec(BaseModel):
    section: str = ""
    objective: str = ""
    queries: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    searches: list[SearchSpec] = Field(default_factory=list)


class QuoteB(BaseModel):
    id: str
    quote: str


class Fact(BaseModel):
    fact: str
    keywords: list[str] = Field(default_factory=list)
    quotes: list[QuoteB] = Field(default_factory=list)


class Facts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


class Op(BaseModel):
    fact: int
    op: Literal["ADD", "UPDATE", "NOOP"] = "ADD"
    note: int | None = None
    merged: str = ""


class Ops(BaseModel):
    ops: list[Op] = Field(default_factory=list)


# ------------------------------------------------------------------------------ states


class BState(TypedDict, total=False):
    question: str
    genre: str
    qtype: str
    sections: list[dict]
    round: int
    blocklist: list[str]
    rethink: str
    novelty: list[float]
    rescoped: bool
    reopen: int
    specs: list[dict]  # this round's searches
    section_texts: list[dict]
    report: str
    trace: Annotated[list[dict], operator.add]


def _outline_text(sections: list[dict]) -> str:
    return "\n".join(f"- {s['id']} [{s['status']}] {s['title']}: {s['question']}" for s in sections)


def _notes_text(store: NoteStore, limit: int = 40) -> str:
    notes = store.notes()[-limit:]
    return "\n".join(f"N{n.id}: {n.content}" for n in notes) or "(none)"


# -------------------------------------------------------------------- context builder


def init_outline(state: BState, config: RunnableConfig) -> Command:
    rt, _, cfg = _cfg(config)
    o = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": OUTLINE.format(
                    question=state["question"],
                    qtypes=prompts.QUESTION_TYPES,
                    genres=prompts.GENRES,
                    max_sections=cfg.max_sections,
                ),
            }
        ],
        Outline,
        max_tokens=1000,
    )
    sections = [s.model_dump() for s in o.sections][: cfg.max_sections] or [
        {"id": "S1", "title": "Answer", "question": state["question"], "status": "PENDING"}
    ]
    for s in sections:
        s["status"] = "PENDING"
    return Command(
        goto="gen_queries",
        update={
            "sections": sections,
            "genre": o.genre,
            "qtype": o.qtype,
            "round": 0,
            "blocklist": [],
            "rethink": "",
            "novelty": [],
            "reopen": 0,
            "trace": [
                {"step": "outline", "qtype": o.qtype, "genre": o.genre, "sections": sections}
            ],
        },
    )


def gen_queries(state: BState, config: RunnableConfig) -> Command:
    rt, store, cfg = _cfg(config)
    with store.lock:
        notes = _notes_text(store)
    plan = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": GEN_QUERIES.format(
                    question=state["question"],
                    outline=_outline_text(state["sections"]),
                    notes=notes,
                    blocklist=state.get("blocklist") or "[]",
                    rethink=state.get("rethink", ""),
                    n=cfg.searches_per_round,
                ),
            }
        ],
        SearchPlan,
        max_tokens=600,
    )
    specs = [s for s in plan.searches if s.queries][: cfg.searches_per_round]
    if not specs:
        pending = [s for s in state["sections"] if s["status"] != "COMPLETE"] or state["sections"]
        specs = [
            SearchSpec(section=s["id"], objective=s["question"], queries=[s["question"]])
            for s in pending[: cfg.searches_per_round]
        ]
    used = [q for s in specs for q in s.queries]
    return Command(
        goto="research_round",
        update={
            "blocklist": (state.get("blocklist") or []) + used,
            "trace": [
                {
                    "step": "queries",
                    "round": state.get("round", 0) + 1,
                    "searches": [s.model_dump() for s in specs],
                }
            ],
            "specs": [s.model_dump() for s in specs],
        },
    )


def _one_search(
    rt: Runtime, store: NoteStore, cfg: LibrarianConfig, state: BState, spec: SearchSpec
) -> dict[str, Any]:
    """Search, read the top new pages, extract facts with verified quotes (one outline gap)."""
    req = SearchRequest(
        query=spec.queries[0],
        objective=spec.objective or spec.queries[0],
        extra_queries=spec.queries[1:3],
        max_results=8,
        exclude_domains=rt.exclude_domains,
    )
    results: list[SearchResult] = []
    with contextlib.suppress(SearchError):
        results.extend(rt.web.search(req))
    if state.get("genre") in ACADEMIC_GENRES:
        with contextlib.suppress(SearchError):
            results.extend(rt.academic.search(SearchRequest(query=spec.queries[0], max_results=5)))
    with store.lock:
        new = [r for r in results if not store.has_source(r.url)]
    for r in new[: cfg.pages_per_search]:
        text = rt.fetcher.fetch(r.url)
        chunks = chunk_text(text) if len(text) > 300 else chunk_text(r.snippet)
        with store.lock:
            store.add_source(r.url, r.title, chunks)
    with store.lock:
        for r in new[cfg.pages_per_search :]:
            if r.snippet:
                store.add_source(r.url, r.title, chunk_text(r.snippet))
        q = f"{spec.objective} {' '.join(spec.queries)}"
        hits = store.search_evidence(q, k=cfg.evidence_k // 2, urls=[r.url for r in new])
        ids = {h.eid for h in hits}
        for h in store.search_evidence(q, k=cfg.evidence_k):
            if len(hits) >= cfg.evidence_k:
                break
            if h.eid not in ids:
                hits.append(h)
                ids.add(h.eid)
    facts = rt.llm.chat_json(
        WRITER_MODEL,
        [
            {
                "role": "user",
                "content": EXTRACT_NOTES.format(
                    question=state["question"],
                    section=spec.objective,
                    evidence=format_evidence([(h.eid, h.title, h.text) for h in hits]),
                ),
            }
        ],
        Facts,
        max_tokens=900,
    )
    kept = []
    with store.lock:
        for f in facts.facts[:5]:
            ok_ids = []
            for qt in f.quotes:
                ev = store.get_evidence(qt.id)
                if ev and quote_supported(qt.quote, ev.text) and qt.id not in ok_ids:
                    ok_ids.append(qt.id)
            if ok_ids:
                kept.append(
                    {
                        "fact": f.fact,
                        "keywords": f.keywords,
                        "evidence_ids": ok_ids,
                        "section": spec.section,
                    }
                )
    return {
        "facts": kept,
        "n_results": len(results),
        "n_new": len(new),
        "dropped": len(facts.facts[:5]) - len(kept),
    }


def research_round(state: BState, config: RunnableConfig) -> Command:
    """Run this round's searches concurrently, then file the facts as notes (Mem0 ops)."""
    rt, store, cfg = _cfg(config)
    specs = [SearchSpec(**s) for s in state.get("specs") or []]
    with ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _one_search, rt, store, cfg, state, s)
            for s in specs
        ]
        outs = [f.result() for f in futures]
    facts = [f for o in outs for f in o["facts"]]
    n_res = sum(o["n_results"] for o in outs)
    novelty = sum(o["n_new"] for o in outs) / n_res if n_res else 0.0
    ops_applied = {"ADD": 0, "UPDATE": 0, "NOOP": 0}
    if facts:
        with store.lock:
            neighbours = [store.search_notes(f["fact"], k=3) for f in facts]
        items = []
        for i, (f, nb) in enumerate(zip(facts, neighbours, strict=True), 1):
            existing = "; ".join(f"[{n.id}] {n.content}" for n in nb) or "(none)"
            items.append(f"Fact {i}: {f['fact']}\n  Similar existing notes: {existing}")
        if any(neighbours):
            ops = rt.llm.chat_json(
                FAST_MODEL,
                [{"role": "user", "content": MANAGE.format(items="\n".join(items))}],
                Ops,
                max_tokens=150 + 120 * len(facts),
            ).ops
        else:
            ops = [Op(fact=i, op="ADD") for i in range(1, len(facts) + 1)]
        by_fact = {o.fact: o for o in ops}
        with store.lock:
            for i, f in enumerate(facts, 1):
                op = by_fact.get(i, Op(fact=i, op="ADD"))
                if op.op == "NOOP":
                    ops_applied["NOOP"] += 1
                    continue
                if op.op == "UPDATE" and op.note is not None and store.get_note(op.note):
                    old = store.get_note(op.note)
                    ev_ids = list(dict.fromkeys(old.evidence_ids + f["evidence_ids"]))
                    store.add_note(
                        op.merged or f["fact"],
                        f["keywords"],
                        ev_ids,
                        f["section"],
                        replaces=op.note,
                    )
                    ops_applied["UPDATE"] += 1
                else:
                    store.add_note(f["fact"], f["keywords"], f["evidence_ids"], f["section"])
                    ops_applied["ADD"] += 1
    return Command(
        goto="update_outline",
        update={
            "round": state.get("round", 0) + 1,
            "novelty": (state.get("novelty") or []) + [round(novelty, 2)],
            "trace": [
                {
                    "step": "round",
                    "round": state.get("round", 0) + 1,
                    "facts": len(facts),
                    "dropped_unverified": sum(o["dropped"] for o in outs),
                    "novelty": round(novelty, 2),
                    "ops": ops_applied,
                }
            ],
        },
    )


def update_outline(state: BState, config: RunnableConfig) -> Command:
    """UPDATEOG + stopping control (coverage, round cap, stagnation -> re-thinker)."""
    rt, store, cfg = _cfg(config)
    with store.lock:
        notes = _notes_text(store)
    upd = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": UPDATE_OUTLINE.format(
                    question=state["question"],
                    outline=_outline_text(state["sections"]),
                    notes=notes,
                ),
            }
        ],
        OutlineUpdate,
        max_tokens=1000,
    )
    sections = [s.model_dump() for s in upd.sections][: cfg.max_sections + 2] or state["sections"]
    coverage = sum(s["status"] == "COMPLETE" for s in sections) / len(sections)
    nov = (state.get("novelty") or [1.0])[-1]
    rnd = state.get("round", 0)
    trace = [
        {
            "step": "outline_update",
            "round": rnd,
            "coverage": round(coverage, 2),
            "rescoped": upd.rescoped,
            "reason": upd.reason,
            "sections": sections,
        }
    ]
    update: dict[str, Any] = {
        "sections": sections,
        "rescoped": state.get("rescoped") or upd.rescoped,
        "trace": trace,
    }
    if coverage >= 1.0 or rnd >= cfg.max_rounds:
        return Command(goto="write_sections", update=update)
    update["rethink"] = (
        "Novelty is low: previous searches return the same pages. Rethink the approach: use "
        "different entity names, list pages, or official sources."
        if nov < cfg.stagnation_novelty
        else ""
    )
    return Command(goto="gen_queries", update=update)


# ---------------------------------------------------------------------- report writer


def write_sections(state: BState, config: RunnableConfig) -> Command:
    rt, store, cfg = _cfg(config)

    def one(sec: dict) -> dict:
        with store.lock:
            notes = store.search_notes(f"{sec['title']} {sec['question']}", k=6)
            ev_ids: list[str] = []
            for n in notes:
                ev_ids += [e for e in n.evidence_ids if e not in ev_ids]
            evs = [e for e in (store.get_evidence(i) for i in ev_ids[:8]) if e]
        res = rt.llm.chat(
            WRITER_MODEL,
            [
                {
                    "role": "user",
                    "content": WRITE_SECTION.format(
                        question=state["question"],
                        title=sec["title"],
                        section_q=sec["question"],
                        notes="\n".join(
                            f"- {n.content} [{', '.join(n.evidence_ids)}]" for n in notes
                        )
                        or "(none)",
                        evidence=format_evidence([(e.eid, e.title, e.text) for e in evs], 1200)
                        or "(none)",
                    ),
                }
            ],
            max_tokens=500,
        )
        return {"id": sec["id"], "title": sec["title"], "text": res.text.strip()}

    with ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
        futures = [pool.submit(contextvars.copy_context().run, one, s) for s in state["sections"]]
        texts = [f.result() for f in futures]
    return Command(goto="finalize", update={"section_texts": texts})


def finalize(state: BState, config: RunnableConfig) -> Command:
    rt, _, cfg = _cfg(config)
    sections = "\n\n".join(f"## {s['title']}\n{s['text']}" for s in state["section_texts"])
    res = rt.llm.chat(
        WRITER_MODEL,
        [{"role": "user", "content": FINAL.format(question=state["question"], sections=sections)}],
        max_tokens=3000,
        reasoning=True,
    )
    report = f"{sections}\n\n## Conclusion\n{res.text.strip()}"
    if state.get("reopen", 0) >= cfg.reopen_iterations:
        return Command(goto=END, update={"report": report})
    v = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": prompts.VERIFY.format(
                    question=state["question"], draft=res.text, atoms=sections
                ),
            }
        ],
        Verdict,
        max_tokens=400,
    )
    trace = [
        {
            "step": "global_check",
            "complete": v.complete,
            "problems": v.problems,
            "missing": v.missing_subquestions,
        }
    ]
    if not v.missing_subquestions:
        return Command(goto=END, update={"report": report, "trace": trace})
    n = len(state["sections"])
    new = [
        {"id": f"S{n + i + 1}", "title": q[:60], "question": q, "status": "PENDING"}
        for i, q in enumerate(v.missing_subquestions[:2])
    ]
    return Command(
        goto="gen_queries",
        update={
            "sections": state["sections"] + new,
            "reopen": state.get("reopen", 0) + 1,
            "trace": trace,
        },
    )


def build_graph():
    g = StateGraph(BState)
    for name, fn in [
        ("init_outline", init_outline),
        ("gen_queries", gen_queries),
        ("research_round", research_round),
        ("update_outline", update_outline),
        ("write_sections", write_sections),
        ("finalize", finalize),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "init_outline")
    return g.compile()


graph = build_graph()


@dataclass
class LibrarianAgent:
    settings: LibrarianConfig = field(default_factory=LibrarianConfig)

    def __call__(self, rt: Runtime, question: str) -> AgentOutput:
        store = NoteStore(rt.llm.embed, use_vectors=self.settings.use_vectors)
        try:
            config: RunnableConfig = {
                "configurable": {"runtime": rt, "store": store, "settings": self.settings},
                "recursion_limit": 100,
            }
            final = graph.invoke({"question": question.strip()}, config)
            report = final.get("report", "")
            with store.lock:
                evidence = {}
                for eid in re.findall(r"E\d+", report):
                    ev = store.get_evidence(eid)
                    if ev:
                        evidence[eid] = {"url": ev.url, "title": ev.title, "text": ev.text}
                notes = store.notes()
                n_ev = store.n_evidence()
            # Only the conclusion's citations are judged for the final answer; all are kept.
            out = AgentOutput.from_report(report, evidence, trace=final.get("trace") or [])
            out.notes = {
                "qtype": final.get("qtype"),
                "genre": final.get("genre"),
                "rounds": final.get("round"),
                "sections": len(final.get("sections") or []),
                "coverage": sum(s["status"] == "COMPLETE" for s in final.get("sections") or [])
                / max(1, len(final.get("sections") or [])),
                "notes": len(notes),
                "evidence_units": n_ev,
                "rescoped": final.get("rescoped"),
                "novelty": final.get("novelty"),
            }
            out.trace.append({"step": "notes", "notes": [n.__dict__ for n in notes]})
            return out
        finally:
            store.close()
