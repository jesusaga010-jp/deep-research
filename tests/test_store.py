import re
import zlib

import numpy as np
import pytest

from frugal_dr.config import EMBED_DIM
from frugal_dr.store import MemoryStore, fts_query, rrf


def fake_embed(texts):
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, zlib.crc32(w.encode()) % EMBED_DIM] += 1.0
        n = np.linalg.norm(out[i])
        if n:
            out[i] /= n
    return out


@pytest.fixture
def store():
    s = MemoryStore(fake_embed)
    yield s
    s.close()


@pytest.fixture
def lexical_store():
    s = MemoryStore(fake_embed, use_vectors=False)
    yield s
    s.close()


def fill(s):
    s.add_source(
        "https://a.org/volcano",
        "Volcanoes",
        ["Volcanic eruptions release magma and ash from deep underground."],
    )
    s.add_source(
        "https://b.org/cats",
        "Cats",
        ["Domestic cats are small carnivorous mammals that purr."],
    )
    s.add_source(
        "https://c.org/bridge",
        "Bridges",
        ["The Golden Gate suspension bridge spans the strait in San Francisco."],
    )


def test_add_source_dedupes_urls(store):
    ids = store.add_source("https://x.org", "T", ["one", "two"])
    assert len(ids) == 2
    assert store.has_source("https://x.org")
    assert store.add_source("https://x.org", "T", ["three"]) == []
    assert store.n_evidence() == 2


def test_add_source_empty_chunks_ignored(store):
    assert store.add_source("https://x.org", "T", []) == []
    assert not store.has_source("https://x.org")


def test_get_evidence(store):
    ids = store.add_source("https://x.org", "Title", ["body text"])
    ev = store.get_evidence(f"E{ids[0]}")
    assert ev.url == "https://x.org" and ev.title == "Title" and ev.text == "body text"
    assert ev.eid == f"E{ids[0]}"
    assert store.get_evidence("E9999") is None
    assert store.get_evidence("bogus") is None


def test_search_evidence_relevant_first(store):
    fill(store)
    res = store.search_evidence("which cats purr as mammals", k=3)
    assert res[0].url == "https://b.org/cats"
    res = store.search_evidence("magma ash eruptions", k=3)
    assert res[0].url == "https://a.org/volcano"


def test_search_evidence_k_limit(store):
    fill(store)
    assert len(store.search_evidence("bridge cats volcanic", k=2)) == 2


def test_search_evidence_urls_filter(store):
    fill(store)
    res = store.search_evidence("cats purr", k=5, urls=["https://a.org/volcano"])
    assert res
    assert {r.url for r in res} == {"https://a.org/volcano"}


def test_search_evidence_empty_store(store):
    assert store.search_evidence("anything") == []


def test_search_evidence_lexical_only(lexical_store):
    fill(lexical_store)
    res = lexical_store.search_evidence("golden gate bridge")
    assert [r.url for r in res] == ["https://c.org/bridge"]


def test_find_atom_identical_question(store):
    store.add_atom("Who wrote the novel Dune?", "Frank Herbert", ["E1", "E2"], 0.9)
    atom = store.find_atom("Who wrote the novel Dune?")
    assert atom is not None
    assert atom.answer == "Frank Herbert"
    assert atom.evidence_ids == ["E1", "E2"]
    assert atom.similarity == pytest.approx(1.0, abs=1e-4)


def test_find_atom_rejects_unrelated(store):
    store.add_atom("Who wrote the novel Dune?", "Frank Herbert", ["E1"], 0.9)
    assert store.find_atom("How tall is Mount Everest in meters?") is None


def test_find_atom_none_when_empty(store):
    assert store.find_atom("anything") is None


def test_find_atom_without_vectors(lexical_store):
    lexical_store.add_atom("Who wrote the novel Dune?", "Frank Herbert", [], 0.8)
    assert lexical_store.find_atom("Who wrote the novel Dune?").answer == "Frank Herbert"
    assert lexical_store.find_atom("Mount Everest height meters") is None
    assert lexical_store.atoms()[0].evidence_ids == []


def test_atoms_listing(store):
    store.add_atom("q1 alpha", "a1", ["E1"], 0.5)
    store.add_atom("q2 beta", "a2", [], 1.0)
    assert [a.answer for a in store.atoms()] == ["a1", "a2"]


def test_fts_query_strips_stopwords_and_quotes():
    assert fts_query("What is the capital of France?") == '"capital" OR "france"'


def test_fts_query_dedupes_and_limits():
    assert fts_query("Paris paris PARIS") == '"paris"'
    q = fts_query(" ".join(f"w{i}" for i in range(50)), max_terms=5)
    assert q.count(" OR ") == 4


def test_fts_query_only_stopwords_is_empty():
    assert fts_query("the of and") == ""
    assert fts_query("") == ""


def test_fts_query_neutralizes_operators():
    q = fts_query('foo" AND (bar) NOT')
    assert q == '"foo" OR "bar" OR "not"'


def test_rrf_ordering_and_scores():
    scores = rrf([[1, 2, 3], [3, 2, 9]], k=60)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 62)
    assert scores[1] == pytest.approx(1 / 61)
    ordered = sorted(scores, key=lambda d: -scores[d])
    assert ordered[:2] == [3, 2]  # 3: ranks 3 and 1; 2: rank 2 in both
    assert ordered[-1] == 9
    assert rrf([]) == {}
