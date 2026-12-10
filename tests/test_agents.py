"""Offline tests of the agent graphs with a fake Runtime (no network, no cost)."""

import re
import threading
import zlib

import numpy as np
import pytest

from frugal_dr.agents.baselines import closed_book, simple_rag
from frugal_dr.agents.cartesian import (
    CartesianAgent,
    CartesianConfig,
    Extraction,
    Plan,
    Queries,
    Selection,
    Verdict,
)
from frugal_dr.agents.librarian import (
    Facts,
    LibrarianAgent,
    LibrarianConfig,
    Ops,
    Outline,
    OutlineUpdate,
    SearchPlan,
)
from frugal_dr.config import EMBED_DIM
from frugal_dr.llm import ChatResult
from frugal_dr.runtime import Runtime
from frugal_dr.search.base import SearchResult

QUESTION = "In what year was the director of the film Foo born?"
FACT1 = "Alice Zed directed the film Foo in 1999."
FACT2 = "Alice Zed was born in 1950."
FILLER = " The archive keeps many unrelated notes about weather and gardening." * 4


def fake_embed(texts):
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, zlib.crc32(w.encode()) % EMBED_DIM] += 1.0
        n = np.linalg.norm(out[i])
        if n:
            out[i] /= n
    return out


def _evidence_ids(prompt):
    return re.findall(r"^\[(E\d+)\] \(", prompt, re.M)


def _id_containing(prompt, sentence):
    """Id of the evidence block of ``prompt`` that contains ``sentence``."""
    pos = prompt.find(sentence)
    if pos < 0:
        return None
    ids = [(m.start(), m.group(1)) for m in re.finditer(r"^\[(E\d+)\] \(", prompt, re.M)]
    before = [i for p, i in ids if p < pos]
    return before[-1] if before else None


class FakeLLM:
    def __init__(self, *, verbatim=True, verdicts=None, outline_status="COMPLETE", ops=None):
        self.verbatim = verbatim
        self.verdicts = list(verdicts or [])  # list of missing_subquestions lists
        self.outline_status = outline_status
        self.ops = ops
        self.calls = []  # (kind, prompt)
        self.lock = threading.Lock()

    def count(self, kind):
        return sum(1 for k, _ in self.calls if k == kind)

    def prompts(self, kind):
        return [p for k, p in self.calls if k == kind]

    def _log(self, kind, prompt):
        with self.lock:
            self.calls.append((kind, prompt))

    def embed(self, texts):
        return fake_embed(texts)

    def chat(
        self, model, messages, *, max_tokens=1500, temperature=0.0, json_mode=False, reasoning=False
    ):
        p = messages[-1]["content"]
        ids = _evidence_ids(p)
        cite = f" [{ids[0]}]" if ids else ""
        if p.startswith("Answer the question from your own knowledge"):
            kind, text = "closed_book", "I recall it.\nAnswer: 1950"
        elif p.startswith("Answer the question using the search results"):
            kind, text = "rag", f"The director was born in 1950.{cite} [E99]\nAnswer: 1950"
        elif p.startswith("Answer the question using ONLY the verified"):
            kind, text = "write", f"Alice Zed was born in 1950.{cite}\nAnswer: 1950"
        elif p.startswith("Write one section"):
            kind, text = "section", f"Alice Zed was born in 1950.{cite}"
        elif p.startswith("Compose the final answer"):
            kind = "final"
            first = re.search(r"\[(E\d+)\]", p)
            text = (
                f"She was born in 1950. [{first.group(1)}]\nAnswer: 1950"
                if first
                else "Answer: 1950"
            )
        else:
            raise AssertionError(f"unrouted chat prompt: {p[:80]}")
        self._log(kind, p)
        return ChatResult(text, {}, 0.0, 0.0, False)

    def chat_json(self, model, messages, schema, *, max_tokens=1500, attempts=2):
        p = messages[-1]["content"]
        name = schema.__name__
        self._log(name, p)
        if name == "Plan":
            return Plan(
                qtype="factual",
                genre="humanities_history",
                readings=["the director's birth year"],
                subquestions=[
                    {"id": "S1", "question": "Who directed the film Foo?", "depends_on": []},
                    {
                        "id": "S2",
                        "question": "In what year was {S1} born?",
                        "depends_on": ["S1"],
                    },
                ],
            )
        if name == "Queries":
            return Queries(objective="find the page", queries=["film Foo director", "Foo credits"])
        if name == "Selection":
            return Selection(selected=[1, 2])
        if name == "Extraction":
            sub = re.search(r"Sub-question: (.*)", p).group(1)
            born = "born" in sub or "birth" in sub
            sentence, answer = (FACT2, "1950") if born else (FACT1, "Alice Zed")
            eid = _id_containing(p, sentence)
            if eid is None:
                return Extraction(status="no_candidate")
            quote = sentence if self.verbatim else "words that never appear anywhere"
            return Extraction(
                status="answered",
                answer=answer,
                quotes=[{"id": eid, "quote": quote}],
                confidence=0.9,
            )
        if name == "Verdict":
            missing = self.verdicts.pop(0) if self.verdicts else []
            return Verdict(
                complete=not missing, problems="x" if missing else "", missing_subquestions=missing
            )
        if name == "Same":
            return schema(same=False)
        if name == "Outline":
            return Outline(
                qtype="factual",
                genre="humanities_history",
                sections=[
                    {"id": "S1", "title": "Director", "question": "Who directed Foo?"},
                    {"id": "S2", "title": "Birth", "question": "When was Alice Zed born?"},
                ],
            )
        if name == "SearchPlan":
            return SearchPlan(
                searches=[{"section": "S1", "objective": "Foo director", "queries": ["Foo film"]}]
            )
        if name == "Facts":
            out = []
            for s in (FACT1, FACT2):
                eid = _id_containing(p, s)
                if eid:
                    out.append(
                        {"fact": s, "keywords": ["alice"], "quotes": [{"id": eid, "quote": s}]}
                    )
            return Facts(facts=out)
        if name == "Ops":
            n = len(re.findall(r"^Fact \d+:", p, re.M))
            if self.ops == "update":
                return Ops(
                    ops=[
                        {"fact": i, "op": "UPDATE", "note": i, "merged": f"merged note {i}"}
                        for i in range(1, n + 1)
                    ]
                )
            return Ops(ops=[{"fact": i, "op": "NOOP"} for i in range(1, n + 1)])
        if name == "OutlineUpdate":
            secs = re.findall(r"^- (S\d+) \[\w+\] (.*?): (.*)$", p, re.M)
            return OutlineUpdate(
                sections=[
                    {"id": i, "title": t, "question": q, "status": self.outline_status}
                    for i, t, q in secs
                ]
            )
        raise AssertionError(f"unrouted schema {name}")


class FakeSearch:
    def __init__(self, prefix):
        self.prefix = prefix
        self.requests = []

    def search(self, req, providers=None):
        self.requests.append(req)
        return [
            SearchResult(
                url=f"https://{self.prefix}.example.org/page{i}",
                title=f"Page {i}",
                snippet=f"{FACT1} {FACT2}",
                source=self.prefix,
            )
            for i in (1, 2, 3)
        ]


class FakeFetcher:
    def __init__(self):
        self.urls = []

    def fetch(self, url):
        self.urls.append(url)
        return f"Source {url}\n\n{FACT1} {FACT2}\n\n{FILLER}"


def make_rt(**kw):
    return Runtime(
        llm=FakeLLM(**kw),
        web=FakeSearch("web"),
        academic=FakeSearch("acad"),
        fetcher=FakeFetcher(),
        exclude_domains=[],
    )


# ----------------------------------------------------------------------------- baselines


def test_closed_book():
    rt = make_rt()
    out = closed_book(rt, QUESTION)
    assert out.final_answer == "1950"
    assert out.evidence == {}
    assert rt.llm.count("closed_book") == 1


def test_simple_rag_restricts_evidence_to_cited():
    rt = make_rt()
    out = simple_rag(rt, QUESTION, k=2)
    assert out.final_answer == "1950"
    # E1 and E99 are cited; E99 does not exist, E2 exists but is not cited.
    assert set(out.evidence) == {"E1"}
    assert out.evidence["E1"]["url"] == "https://web.example.org/page1"
    assert out.evidence["E1"]["title"] == "Page 1"
    assert FACT2 in out.evidence["E1"]["text"]
    assert out.trace[0]["step"] == "search" and len(out.trace[0]["urls"]) == 2
    assert rt.web.requests[0].max_results == 2


# ----------------------------------------------------------------------------- cartesian


def test_cartesian_happy_path():
    rt = make_rt()
    out = CartesianAgent()(rt, QUESTION)
    llm = rt.llm
    assert out.final_answer == "1950"
    assert out.notes["n_subquestions"] == 2
    assert out.notes["verified_atoms"] == 2
    assert out.notes["reused_atoms"] == 0
    atoms = next(s for s in out.trace if s["step"] == "atoms")["atoms"]
    by_sid = {a["sid"]: a for a in atoms}
    assert by_sid["S1"]["answer"] == "Alice Zed" and by_sid["S1"]["verified"]
    assert by_sid["S2"]["answer"] == "1950" and by_sid["S2"]["verified"]
    assert by_sid["S2"]["question"] == "In what year was Alice Zed born?"
    # The dependent sub-question received S1's answer in every prompt that mentions it.
    s2_prompts = [p for p in llm.prompts("Extraction") if "born?" in p]
    assert s2_prompts and all("In what year was Alice Zed born?" in p for p in s2_prompts)
    assert all("{S1}" not in p for k, p in llm.calls if k != "Plan")
    # S1 ran before S2 (a level at a time): S2's query prompt has S1 in "facts".
    q_s2 = [p for p in llm.prompts("Queries") if "Sub-question: In what year" in p]
    assert q_s2 and "Alice Zed" in q_s2[0]
    # Cited evidence carries url / title / text.
    assert out.evidence
    for ev in out.evidence.values():
        assert ev["url"].startswith("https://web.example.org/page")
        assert ev["title"].startswith("Page")
        assert FACT2 in ev["text"] or FACT1 in ev["text"]
    steps = {s["step"] for s in out.trace}
    assert {"plan", "search", "read", "safeguards", "atoms"} <= steps
    assert llm.count("Plan") == 1 and llm.count("Verdict") == 1
    assert rt.fetcher.urls  # pages were fully read
    assert not rt.academic.requests  # humanities genre: no academic search


def test_cartesian_academic_genre_uses_academic_search():
    rt = make_rt()
    orig = rt.llm.chat_json

    def patched(model, messages, schema, **kw):
        res = orig(model, messages, schema, **kw)
        if schema is Plan:
            res.genre = "natural_sciences_health"
        return res

    rt.llm.chat_json = patched
    CartesianAgent()(rt, QUESTION)
    assert rt.academic.requests


def test_cartesian_safeguards_unverified_after_retries():
    rt = make_rt(verbatim=False)
    out = CartesianAgent(CartesianConfig(max_rounds=2))(rt, QUESTION)
    llm = rt.llm
    guards = [s for s in out.trace if s["step"] == "safeguards"]
    assert len(guards) == 4  # 2 sub-questions x 2 rounds
    assert all(not g["verbatim"] and g["candidate"] and g["confidence"] for g in guards)
    assert [g["round"] for g in guards if g["sid"] == "S1"] == [1, 2]
    assert llm.count("Queries") == 4  # one retry per sub-question
    assert any("failed checks" in p for p in llm.prompts("Queries"))
    atoms = next(s for s in out.trace if s["step"] == "atoms")["atoms"]
    assert len(atoms) == 2 and not any(a["verified"] for a in atoms)
    assert all(a["evidence_ids"] == [] for a in atoms)
    assert out.notes["verified_atoms"] == 0
    assert any("(unverified)" in p for p in llm.prompts("write"))
    assert out.final_answer == "1950"


def test_cartesian_verifier_reopens_once():
    rt = make_rt(verdicts=[["Which studio produced the film Foo?"]])
    out = CartesianAgent(CartesianConfig(verify_iterations=1))(rt, QUESTION)
    llm = rt.llm
    assert llm.count("Plan") == 1
    assert llm.count("Queries") == 3  # S1, S2 + the one reopened sub-question
    assert llm.count("write") == 2
    assert llm.count("Verdict") == 1  # second pass skips the verifier (iteration cap)
    assert out.notes["n_subquestions"] == 3
    verify_steps = [s for s in out.trace if s["step"] == "verify"]
    assert len(verify_steps) == 1 and verify_steps[0]["missing"]
    atoms = next(s for s in out.trace if s["step"] == "atoms")["atoms"]
    assert atoms[-1]["sid"] == "S3"


def test_cartesian_verify_iterations_cap():
    verdicts = [["Which studio produced Foo?"], ["Where was Foo premiered?"], ["Third zebra?"]]
    rt = make_rt(verdicts=list(verdicts))
    out = CartesianAgent(CartesianConfig(verify_iterations=2))(rt, QUESTION)
    llm = rt.llm
    assert llm.count("Verdict") == 2
    assert llm.count("Queries") == 4
    assert llm.count("write") == 3
    assert out.notes["n_subquestions"] == 4
    assert len(llm.verdicts) == 1  # third verdict never consumed


def test_cartesian_verifier_disabled():
    rt = make_rt(verdicts=[["Which studio produced Foo?"]])
    CartesianAgent(CartesianConfig(use_verifier=False))(rt, QUESTION)
    assert rt.llm.count("Verdict") == 0 and rt.llm.count("Queries") == 2


# ----------------------------------------------------------------------------- librarian


def test_librarian_runs_to_end_and_stops_on_full_coverage():
    rt = make_rt()
    out = LibrarianAgent()(rt, QUESTION)
    llm = rt.llm
    assert llm.count("OutlineUpdate") == 1
    assert out.notes["rounds"] == 1
    assert out.notes["coverage"] == 1.0
    assert out.notes["notes"] >= 1
    assert out.notes["sections"] == 2
    assert "## Director" in out.report and "## Birth" in out.report
    assert "## Conclusion" in out.report
    assert out.final_answer == "1950"
    assert out.evidence
    for ev in out.evidence.values():
        assert ev["url"].startswith("https://web.example.org/")
    steps = [s["step"] for s in out.trace]
    assert steps[:4] == ["outline", "queries", "round", "outline_update"]
    assert "global_check" in steps and steps[-1] == "notes"
    round_step = next(s for s in out.trace if s["step"] == "round")
    assert round_step["ops"]["ADD"] == 2 and round_step["dropped_unverified"] == 0
    stored = next(s for s in out.trace if s["step"] == "notes")["notes"]
    assert {n["content"] for n in stored} == {FACT1, FACT2}
    assert llm.count("section") == 2
    assert llm.count("Ops") == 0  # empty memory: no manager call
    assert llm.count("Verdict") == 1


def test_librarian_round_cap_and_update_op():
    rt = make_rt(outline_status="PENDING", ops="update")
    out = LibrarianAgent(LibrarianConfig(max_rounds=2))(rt, QUESTION)
    llm = rt.llm
    assert llm.count("OutlineUpdate") == 2
    assert out.notes["rounds"] == 2
    assert out.notes["coverage"] == 0.0
    assert llm.count("SearchPlan") == 2
    rounds = [s for s in out.trace if s["step"] == "round"]
    assert rounds[0]["ops"]["ADD"] == 2
    assert rounds[1]["ops"]["UPDATE"] == 2
    stored = next(s for s in out.trace if s["step"] == "notes")["notes"]
    assert (
        sorted(n["content"] for n in stored) == ["merged note 1", "merged note 2"]
        or len(stored) == 2
    )
    # Evidence of the replaced notes is kept.
    assert all(n["evidence_ids"] for n in stored)
    # Low novelty on round 2 (same pages) is not an issue for the cap; novelty recorded.
    assert out.notes["novelty"][0] > out.notes["novelty"][1]


def test_librarian_reopens_once_on_global_check():
    rt = make_rt(verdicts=[["Which studio produced Foo?"], ["never used"]])
    out = LibrarianAgent()(rt, QUESTION)
    llm = rt.llm
    assert llm.count("Verdict") == 1  # reopen_iterations=1 caps it
    assert llm.count("OutlineUpdate") == 2
    assert out.notes["sections"] == 3
    assert llm.count("section") == 2 + 3
    assert len([s for s in out.trace if s["step"] == "global_check"]) == 1


@pytest.mark.parametrize("use_vectors", [True, False])
def test_librarian_without_vectors(use_vectors):
    out = LibrarianAgent(LibrarianConfig(use_vectors=use_vectors))(make_rt(), QUESTION)
    assert out.final_answer == "1950"
