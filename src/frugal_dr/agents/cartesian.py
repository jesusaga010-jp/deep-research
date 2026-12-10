"""Proposal A, "Hybrid Cartesian", as a LangGraph state graph.

"Cartesian" is only a label: the agent makes one fixed plan of sub-questions, organised as a DAG
(a dependency graph), and researches independent sub-questions in parallel.

Structure follows LangChain's open_deep_research (typed states, nodes returning ``Command``,
a compiled research subgraph invoked by the parent graph), adapted to a fixed plan of sub-questions:

    plan -> research (subgraph per sub-question, in dependency order) -> write -> verify
                 ^                                                          |
                 +------------------ missing sub-questions (once) ---------+

Research subgraph, one sub-question:
    reuse_atom -> make_queries -> search -> read -> extract -> safeguards -> (retry | done)
"""

from __future__ import annotations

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
from frugal_dr.config import FAST_MODEL, WRITER_MODEL
from frugal_dr.runtime import Runtime
from frugal_dr.search.base import SearchError, SearchRequest, SearchResult
from frugal_dr.search.fetch import chunk_text
from frugal_dr.store import MemoryStore

# --------------------------------------------------------------------------- configuration


@dataclass
class CartesianConfig:
    """Knobs of Proposal A (read from ``config["configurable"]``)."""

    max_subquestions: int = 5
    max_rounds: int = 2  # search rounds per sub-question (insurance / reformulation)
    pages_per_round: int = 3  # pages fully read per round
    search_results: int = 8
    evidence_k: int = 8  # chunks shown to the extractor
    min_confidence: float = 0.5
    atom_reuse_cosine: float = 0.85
    verify_iterations: int = 1
    max_parallel: int = 3  # independent sub-questions researched concurrently
    use_vectors: bool = True  # hybrid retrieval; False = BM25 only (ablation)
    use_verifier: bool = True


# Genre profile: genres that also query the academic APIs and get extra rounds.
ACADEMIC_GENRES = {"natural_sciences_health", "technology_ai_engineering", "social_sciences_policy"}
STRICT_GENRES = {"natural_sciences_health", "law_regulation"}


def _cfg(config: RunnableConfig) -> tuple[Runtime, MemoryStore, CartesianConfig]:
    c = config["configurable"]
    return c["runtime"], c["store"], c.get("settings") or CartesianConfig()


# ------------------------------------------------------------------- structured outputs


class SubQ(BaseModel):
    id: str
    question: str
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    qtype: str = "factual"
    genre: str = "humanities_history"
    readings: list[str] = Field(default_factory=list)
    chosen_reading: int = 0
    simple: bool = False
    subquestions: list[SubQ] = Field(default_factory=list)


class Queries(BaseModel):
    objective: str = ""
    queries: list[str] = Field(default_factory=list)


class Selection(BaseModel):
    selected: list[int] = Field(default_factory=list)


class Quote(BaseModel):
    id: str
    quote: str


class Extraction(BaseModel):
    status: Literal["answered", "partial", "no_candidate"] = "no_candidate"
    answer: str = ""
    quotes: list[Quote] = Field(default_factory=list)
    confidence: float = 0.0
    missing: str = ""


class Verdict(BaseModel):
    complete: bool = True
    problems: str = ""
    missing_subquestions: list[str] = Field(default_factory=list)


class Same(BaseModel):
    same: bool = False


# ------------------------------------------------------------------------------ states


class ResearchState(TypedDict, total=False):
    """One sub-question being researched."""

    question: str
    genre: str
    sid: str
    subquestion: str  # with dependency answers substituted
    facts: str
    round: int
    blocklist: list[str]
    feedback: str
    queries: Queries
    results: list[dict]
    evidence_ids: list[str]
    extraction: dict
    atom: dict  # output: {sid, question, answer, evidence_ids, confidence, verified, reused}
    trace: Annotated[list[dict], operator.add]


class AgentState(TypedDict, total=False):
    question: str
    plan: dict
    pending: list[dict]  # sub-questions not yet researched
    atoms: Annotated[list[dict], operator.add]
    draft: str
    verify_iterations: int
    report: str
    trace: Annotated[list[dict], operator.add]


# --------------------------------------------------------------------- helper functions


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def quote_supported(quote: str, text: str) -> bool:
    """A quote counts as verbatim if its normalised form appears in the normalised evidence.

    Long quotes may be abbreviated by the model, so for quotes over 12 words it is enough that
    an 8-word window of the quote appears verbatim.
    """
    q, t = _norm(quote), _norm(text)
    if not q:
        return False
    if q in t:
        return True
    words = q.split()
    if len(words) > 12:
        return any(" ".join(words[i : i + 8]) in t for i in range(len(words) - 7))
    return False


def substitute(question: str, facts: dict[str, str]) -> str:
    """Replace ``{S1}`` placeholders with established answers (LAG logic-guided retrieval)."""
    for sid, ans in facts.items():
        question = question.replace("{" + sid + "}", ans)
    return question


def topo_levels(subqs: list[dict]) -> list[list[dict]]:
    """Group sub-questions into dependency levels (topological order, stable within a level)."""
    ids = {s["id"] for s in subqs}
    remaining = list(subqs)
    done: set[str] = set()
    levels: list[list[dict]] = []
    while remaining:
        level = [
            s for s in remaining if all(d in done or d not in ids for d in s.get("depends_on", []))
        ]
        if not level:  # cycle: break it by taking the first remaining item
            level = [remaining[0]]
        levels.append(level)
        done.update(s["id"] for s in level)
        remaining = [s for s in remaining if s["id"] not in done]
    return levels


def _facts_text(atoms: list[dict]) -> str:
    lines = [f"- {a['question']} -> {a['answer']}" for a in atoms if a.get("answer")]
    return "\n".join(lines) or "(none)"


# ------------------------------------------------------------------ research subgraph


def reuse_atom(state: ResearchState, config: RunnableConfig) -> Command:
    """Reuse a verified atom of this investigation if a near-identical sub-question exists."""
    rt, store, cfg = _cfg(config)
    with store.lock:
        atom = store.find_atom(state["subquestion"], cfg.atom_reuse_cosine)
    if atom is not None:
        ok = rt.llm.chat_json(
            FAST_MODEL,
            [
                {
                    "role": "user",
                    "content": prompts.CONFIRM_ATOM.format(
                        new=state["subquestion"], old=atom.question, answer=atom.answer
                    ),
                }
            ],
            Same,
            max_tokens=50,
        )
        if ok.same:
            out = {
                "sid": state["sid"],
                "question": state["subquestion"],
                "answer": atom.answer,
                "evidence_ids": atom.evidence_ids,
                "confidence": atom.confidence,
                "verified": True,
                "reused": True,
            }
            return Command(
                goto=END,
                update={
                    "atom": out,
                    "trace": [
                        {
                            "step": "reuse_atom",
                            "sid": state["sid"],
                            "similarity": round(atom.similarity, 3),
                        }
                    ],
                },
            )
    return Command(goto="make_queries", update={"round": 0, "blocklist": [], "feedback": ""})


def make_queries(state: ResearchState, config: RunnableConfig) -> Command:
    rt, _, _ = _cfg(config)
    q = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": prompts.QUERIES.format(
                    question=state["question"],
                    subquestion=state["subquestion"],
                    facts=state.get("facts") or "(none)",
                    blocklist=state.get("blocklist") or "[]",
                    feedback=state.get("feedback", ""),
                ),
            }
        ],
        Queries,
        max_tokens=300,
    )
    if not q.queries:
        q.queries = [state["subquestion"]]
    return Command(
        goto="search",
        update={"queries": q, "blocklist": (state.get("blocklist") or []) + q.queries},
    )


def search(state: ResearchState, config: RunnableConfig) -> Command:
    """Web search (+ academic APIs for science-like genres); dedupe by URL."""
    rt, _, cfg = _cfg(config)
    q: Queries = state["queries"]
    req = SearchRequest(
        query=q.queries[0],
        objective=q.objective or state["subquestion"],
        extra_queries=q.queries[1:3],
        max_results=cfg.search_results,
        exclude_domains=rt.exclude_domains,
    )
    results: list[SearchResult] = []
    errors: list[str] = []
    try:
        results.extend(rt.web.search(req))
    except SearchError as err:
        errors.append(str(err))
    if state.get("genre") in ACADEMIC_GENRES:
        try:
            results.extend(rt.academic.search(SearchRequest(query=q.queries[0], max_results=5)))
        except SearchError as err:
            errors.append(str(err))
    seen: set[str] = set()
    unique = []
    for r in results:
        if r.url not in seen:
            seen.add(r.url)
            unique.append(r.to_dict())
    return Command(
        goto="read",
        update={
            "results": unique,
            "trace": [
                {
                    "step": "search",
                    "sid": state["sid"],
                    "queries": q.queries,
                    "n_results": len(unique),
                    "errors": errors,
                }
            ],
        },
    )


def read(state: ResearchState, config: RunnableConfig) -> Command:
    """Two-stage URL filter (novelty, then LLM selection), page reading and hybrid retrieval."""
    rt, store, cfg = _cfg(config)
    results = [SearchResult.from_dict(d) for d in state.get("results") or []]
    with store.lock:
        new = [r for r in results if not store.has_source(r.url)]
    novelty = len(new) / len(results) if results else 0.0
    chosen: list[SearchResult] = []
    if new:
        listing = "\n".join(
            f"{i}. {r.title} | {r.url}\n   {r.snippet[:300]!r}" for i, r in enumerate(new, 1)
        )
        sel = rt.llm.chat_json(
            FAST_MODEL,
            [
                {
                    "role": "user",
                    "content": prompts.SELECT.format(
                        subquestion=state["subquestion"], results=listing, n=cfg.pages_per_round
                    ),
                }
            ],
            Selection,
            max_tokens=100,
        )
        picks = [i for i in sel.selected if 1 <= i <= len(new)][: cfg.pages_per_round]
        chosen = [new[i - 1] for i in picks] or new[: cfg.pages_per_round]
    read_urls = []
    for r in chosen:
        text = rt.fetcher.fetch(r.url)
        chunks = chunk_text(text) if len(text) > 300 else []
        with store.lock:
            if chunks:
                store.add_source(r.url, r.title, chunks)
                read_urls.append(r.url)
            elif r.snippet:  # page unreadable: keep the search excerpt as evidence
                store.add_source(r.url, r.title, chunk_text(r.snippet))
    # Search excerpts of the other new results are cheap evidence too.
    with store.lock:
        for r in new:
            if r not in chosen and r.snippet:
                store.add_source(r.url, r.title, chunk_text(r.snippet))
        query = f"{state['subquestion']} {state['queries'].objective}"
        # Half of the slots go to this round's sources so new pages are always seen.
        fresh_urls = [r.url for r in new]
        hits = store.search_evidence(query, k=cfg.evidence_k // 2, urls=fresh_urls)
        seen_ids = {h.eid for h in hits}
        for h in store.search_evidence(query, k=cfg.evidence_k):
            if len(hits) >= cfg.evidence_k:
                break
            if h.eid not in seen_ids:
                hits.append(h)
                seen_ids.add(h.eid)
    return Command(
        goto="extract",
        update={
            "evidence_ids": [h.eid for h in hits],
            "trace": [
                {
                    "step": "read",
                    "sid": state["sid"],
                    "novelty": round(novelty, 2),
                    "read": read_urls,
                    "evidence": [h.eid for h in hits],
                }
            ],
        },
    )


def extract(state: ResearchState, config: RunnableConfig) -> Command:
    rt, store, _ = _cfg(config)
    with store.lock:
        evs = [store.get_evidence(e) for e in state.get("evidence_ids") or []]
    block = format_evidence([(e.eid, e.title, e.text) for e in evs if e])
    ext = rt.llm.chat_json(
        WRITER_MODEL,
        [
            {
                "role": "user",
                "content": prompts.EXTRACT.format(
                    subquestion=state["subquestion"],
                    facts=state.get("facts") or "(none)",
                    evidence=block or "(no evidence found)",
                ),
            }
        ],
        Extraction,
        max_tokens=800,
    )
    return Command(goto="safeguards", update={"extraction": ext.model_dump()})


def safeguards(state: ResearchState, config: RunnableConfig) -> Command:
    """Three checks before an answer becomes a verified atom (LAG-style safeguards):

    1. the extractor found a candidate (RAAC "no candidate" probe);
    2. at least one quote appears verbatim in the evidence it cites;
    3. confidence clears the genre threshold.
    Failing answers trigger another search round with feedback (insurance), up to max_rounds.
    """
    _, store, cfg = _cfg(config)
    ext = Extraction.model_validate(state["extraction"])
    supported: list[str] = []
    with store.lock:
        for q in ext.quotes:
            ev = store.get_evidence(q.id)
            if ev and quote_supported(q.quote, ev.text) and q.id not in supported:
                supported.append(q.id)
    threshold = cfg.min_confidence + (0.1 if state.get("genre") in STRICT_GENRES else 0.0)
    checks = {
        "candidate": ext.status != "no_candidate" and bool(ext.answer.strip()),
        "verbatim": bool(supported),
        "confidence": ext.confidence >= threshold,
    }
    passed = all(checks.values())
    rnd = state.get("round", 0) + 1
    trace = [{"step": "safeguards", "sid": state["sid"], "round": rnd, **checks}]
    if passed or rnd >= cfg.max_rounds:
        atom = {
            "sid": state["sid"],
            "question": state["subquestion"],
            "answer": ext.answer.strip(),
            "evidence_ids": supported,
            "confidence": ext.confidence,
            "verified": passed,
            "reused": False,
        }
        if passed:
            with store.lock:
                store.add_atom(state["subquestion"], atom["answer"], supported, ext.confidence)
        return Command(goto=END, update={"atom": atom, "trace": trace})
    failed = [k for k, v in checks.items() if not v]
    feedback = (
        f"Previous attempt failed checks {failed}. Partial answer: {ext.answer!r}. "
        f"Missing: {ext.missing!r}. Try a different angle or source (e.g. a list page, an "
        "official site, or a more specific entity name)."
    )
    return Command(goto="make_queries", update={"round": rnd, "feedback": feedback, "trace": trace})


def build_research_subgraph():
    g = StateGraph(ResearchState)
    for name, fn in [
        ("reuse_atom", reuse_atom),
        ("make_queries", make_queries),
        ("search", search),
        ("read", read),
        ("extract", extract),
        ("safeguards", safeguards),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "reuse_atom")
    return g.compile()


research_subgraph = build_research_subgraph()

# ------------------------------------------------------------------------ parent graph


def plan(state: AgentState, config: RunnableConfig) -> Command:
    """Classify type/genre, list readings, and decompose into a dependency DAG (one call)."""
    rt, _, cfg = _cfg(config)
    p = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": prompts.PLAN.format(
                    question=state["question"],
                    qtypes=prompts.QUESTION_TYPES,
                    genres=prompts.GENRES,
                    max_sub=cfg.max_subquestions,
                ),
            }
        ],
        Plan,
        max_tokens=1500,
    )
    subqs = [s.model_dump() for s in p.subquestions][: cfg.max_subquestions]
    if p.simple or not subqs:  # warm-up gate: one round, no DAG
        subqs = [{"id": "S1", "question": state["question"], "depends_on": []}]
    return Command(
        goto="research",
        update={
            "plan": p.model_dump(),
            "pending": subqs,
            "verify_iterations": 0,
            "trace": [{"step": "plan", **p.model_dump()}],
        },
    )


def research(state: AgentState, config: RunnableConfig) -> Command:
    """Run the research subgraph for every pending sub-question, level by level.

    Sub-questions in the same dependency level are independent and run concurrently (like the
    parallel researchers of open_deep_research); later levels see earlier answers.
    """
    _, _, cfg = _cfg(config)
    genre = state["plan"].get("genre", "")
    atoms: list[dict] = list(state.get("atoms") or [])
    facts: dict[str, str] = {a["sid"]: a["answer"] for a in atoms}
    new_atoms: list[dict] = []
    trace: list[dict] = []
    for level in topo_levels(state.get("pending") or []):
        inputs = [
            {
                "question": state["question"],
                "genre": genre,
                "sid": s["id"],
                "subquestion": substitute(s["question"], facts),
                "facts": _facts_text(atoms + new_atoms),
                "trace": [],
            }
            for s in level
        ]
        with ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, research_subgraph.invoke, inp, config)
                for inp in inputs
            ]
            outs = [f.result() for f in futures]
        for out in outs:
            atom = out["atom"]
            new_atoms.append(atom)
            facts[atom["sid"]] = atom["answer"]
            trace.extend(out.get("trace") or [])
    return Command(goto="write", update={"atoms": new_atoms, "pending": [], "trace": trace})


def _evidence_for(atoms: list[dict], store: MemoryStore, question: str, k: int = 6):
    ids: list[str] = []
    for a in atoms:
        for e in a["evidence_ids"]:
            if e not in ids:
                ids.append(e)
    with store.lock:
        evs = [store.get_evidence(e) for e in ids]
        # Add a few top chunks for the whole question (covers unverified sub-answers).
        for h in store.search_evidence(question, k=k):
            if h.eid not in ids:
                ids.append(h.eid)
                evs.append(h)
    return [e for e in evs if e is not None]


def write(state: AgentState, config: RunnableConfig) -> Command:
    """Integrated generation: one answer from all atoms, citing evidence IDs."""
    rt, store, _ = _cfg(config)
    atoms = state.get("atoms") or []
    p = state["plan"]
    readings = p.get("readings") or [state["question"]]
    reading = readings[min(p.get("chosen_reading", 0), len(readings) - 1)]
    atom_lines = "\n".join(
        f"- {a['question']} -> {a['answer'] or 'NOT FOUND'} "
        f"[{', '.join(a['evidence_ids'])}]{'' if a['verified'] else ' (unverified)'}"
        for a in atoms
    )
    evs = _evidence_for(atoms, store, state["question"])
    res = rt.llm.chat(
        WRITER_MODEL,
        [
            {
                "role": "user",
                "content": prompts.WRITE.format(
                    question=state["question"],
                    reading=reading,
                    atoms=atom_lines or "(none)",
                    evidence=format_evidence([(e.eid, e.title, e.text) for e in evs], 1200),
                ),
            }
        ],
        max_tokens=3000,
        reasoning=True,
    )
    return Command(goto="verify", update={"draft": res.text})


def verify(state: AgentState, config: RunnableConfig) -> Command:
    """Final check against the original question; may reopen research once (enumeration)."""
    rt, _, cfg = _cfg(config)
    it = state.get("verify_iterations", 0)
    if not cfg.use_verifier or it >= cfg.verify_iterations:
        return Command(goto=END, update={"report": state["draft"]})
    atoms = state.get("atoms") or []
    v = rt.llm.chat_json(
        FAST_MODEL,
        [
            {
                "role": "user",
                "content": prompts.VERIFY.format(
                    question=state["question"], draft=state["draft"], atoms=_facts_text(atoms)
                ),
            }
        ],
        Verdict,
        max_tokens=400,
    )
    trace = [
        {
            "step": "verify",
            "complete": v.complete,
            "problems": v.problems,
            "missing": v.missing_subquestions,
        }
    ]
    if not v.missing_subquestions:
        return Command(goto=END, update={"report": state["draft"], "trace": trace})
    start = len(atoms) + 1
    pending = [
        {"id": f"S{start + i}", "question": q, "depends_on": []}
        for i, q in enumerate(v.missing_subquestions[:2])
    ]
    return Command(
        goto="research",
        update={"pending": pending, "verify_iterations": it + 1, "trace": trace},
    )


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("research", research)
    g.add_node("write", write)
    g.add_node("verify", verify)
    g.add_edge(START, "plan")
    return g.compile()


graph = build_graph()


@dataclass
class CartesianAgent:
    """Callable wrapper: ``CartesianAgent(settings)(runtime, question) -> AgentOutput``."""

    settings: CartesianConfig = field(default_factory=CartesianConfig)

    def __call__(self, rt: Runtime, question: str) -> AgentOutput:
        store = MemoryStore(rt.llm.embed, use_vectors=self.settings.use_vectors)
        try:
            config: RunnableConfig = {
                "configurable": {"runtime": rt, "store": store, "settings": self.settings},
                "recursion_limit": 100,
            }
            final: dict[str, Any] = graph.invoke({"question": question.strip()}, config)
            evidence: dict[str, dict[str, str]] = {}
            with store.lock:
                for eid in re.findall(r"E\d+", final.get("report", "")):
                    ev = store.get_evidence(eid)
                    if ev:
                        evidence[eid] = {"url": ev.url, "title": ev.title, "text": ev.text}
                n_evidence = store.n_evidence()
            p = final.get("plan") or {}
            readings = p.get("readings") or []
            chosen = p.get("chosen_reading", 0)
            notes = {
                "qtype": p.get("qtype"),
                "genre": p.get("genre"),
                "n_subquestions": len(final.get("atoms") or []),
                "verified_atoms": sum(a["verified"] for a in final.get("atoms") or []),
                "reused_atoms": sum(a["reused"] for a in final.get("atoms") or []),
                "discarded_readings": [r for i, r in enumerate(readings) if i != chosen],
                "evidence_units": n_evidence,
            }
            out = AgentOutput.from_report(
                final.get("report", ""), evidence, trace=final.get("trace") or [], notes=notes
            )
            out.trace.append({"step": "atoms", "atoms": final.get("atoms") or []})
            return out
        finally:
            store.close()
