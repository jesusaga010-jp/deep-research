import re
import zlib

import numpy as np
import pytest

from frugal_dr.config import EMBED_DIM
from frugal_dr.notes import NoteStore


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
def ns():
    s = NoteStore(fake_embed)
    yield s
    s.close()


@pytest.fixture
def lexical_ns():
    s = NoteStore(fake_embed, use_vectors=False)
    yield s
    s.close()


EIFFEL = "The Eiffel Tower is located in Paris France and was completed in 1889"
EIFFEL2 = "The Eiffel Tower is located in Paris France and finished in 1889"
CATS = "Domestic cats are small carnivorous mammals that purr"


def test_add_get_roundtrip(ns):
    nid = ns.add_note(EIFFEL, ["eiffel", "paris"], ["E1", "E2"], section="S1")
    note = ns.get_note(nid)
    assert note.content == EIFFEL
    assert note.keywords == ["eiffel", "paris"]
    assert note.evidence_ids == ["E1", "E2"]
    assert note.section == "S1"
    assert note.nid == f"N{nid}"
    assert note.links == []
    assert ns.get_note(9999) is None


def test_update_marks_old_invalid_and_keeps_evidence(ns):
    old = ns.add_note(EIFFEL, ["eiffel"], ["E1"])
    new = ns.add_note(
        "Eiffel Tower, Paris, 1889, 330 m tall", ["eiffel"], ["E1", "E5"], replaces=old
    )
    assert ns.get_note(old) is None
    assert [n.id for n in ns.notes()] == [new]
    assert ns.get_note(new).evidence_ids == ["E1", "E5"]
    assert all(n.id != old for n in ns.search_notes("Eiffel Tower"))


def test_links_between_similar_not_unrelated(ns):
    a = ns.add_note(EIFFEL, ["eiffel"], ["E1"])
    b = ns.add_note(EIFFEL2, ["eiffel"], ["E2"])
    c = ns.add_note(CATS, ["cats"], ["E3"])
    assert b in ns.get_note(a).links
    assert a in ns.get_note(b).links
    assert c not in ns.get_note(a).links
    assert ns.get_note(c).links == []


def test_no_link_to_invalid_note(ns):
    a = ns.add_note(EIFFEL, ["eiffel"], ["E1"])
    b = ns.add_note(EIFFEL2, ["eiffel"], ["E2"], replaces=a)
    assert ns.get_note(b).links == []


def test_search_notes_relevant_first(ns):
    ns.add_note(CATS, ["cats"], ["E3"])
    ns.add_note(EIFFEL, ["eiffel"], ["E1"])
    ns.add_note("Volcanic eruptions release magma and ash", ["volcano"], ["E4"])
    res = ns.search_notes("when was the Eiffel Tower completed in Paris", k=3)
    assert res[0].content == EIFFEL
    assert res[0].score > 0
    assert len(ns.search_notes("cats purr", k=1)) == 1


def test_use_vectors_false(lexical_ns):
    a = lexical_ns.add_note(EIFFEL, ["eiffel"], ["E1"])
    b = lexical_ns.add_note(EIFFEL2, ["eiffel"], ["E2"])
    lexical_ns.add_note(CATS, ["cats"], ["E3"])
    assert lexical_ns.get_note(a).links == []  # links need vectors
    res = lexical_ns.search_notes("Eiffel Tower Paris", k=2)
    assert {n.id for n in res} == {a, b}
    assert lexical_ns.search_notes("zzzunknown") == []
