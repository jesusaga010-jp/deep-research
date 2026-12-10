import pytest

from frugal_dr.eval import frames
from frugal_dr.eval.frames import Item, load, load_sample, sample, save_sample

HEADER = (
    ["", "Prompt", "Answer"]
    + [f"wikipedia_link_{i}" for i in range(1, 11)]
    + ["wikipedia_link_11+", "reasoning_types", "wiki_links"]
)


def write_tsv(path, n=20):
    lines = ["\t".join(HEADER)]
    for i in range(n):
        row = [
            str(i),
            f"  Question {i}? ",
            f"Answer {i} ",
            *["http://w/x"] * 10,
            "",
            f"Numerical{i}",
        ]
        row += [f"['http://w/{i}']"]
        lines.append("\t".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def tsv(tmp_path):
    return write_tsv(tmp_path / "frames.tsv")


def test_load(tsv):
    items = load(tsv)
    assert len(items) == 20
    first = items[0]
    assert first == Item(
        id="frames-0", question="Question 0?", answer="Answer 0", reasoning_types="Numerical0"
    )
    assert items[19].id == "frames-19"


def test_load_skips_short_rows(tmp_path):
    p = tmp_path / "f.tsv"
    p.write_text("\t".join(HEADER) + "\n3\tonly two cols\n", encoding="utf-8")
    assert load(p) == []


def test_sample_deterministic(tsv):
    items = load(tsv)
    a = sample(items, n=5, seed=1)
    assert a == sample(items, n=5, seed=1)
    assert a == sample(list(reversed(items)), n=5, seed=1)  # input order does not matter
    assert [i.id for i in a] != [i.id for i in sample(items, n=5, seed=2)]
    assert len({i.id for i in a}) == 5


def test_sample_too_large_raises(tsv):
    with pytest.raises(ValueError):
        sample(load(tsv), n=100)


def test_save_load_roundtrip(tsv, tmp_path):
    items = sample(load(tsv), n=6, seed=7)
    out = tmp_path / "nested" / "sample.jsonl"
    save_sample(items, out)
    assert load_sample(out) == items


def test_download_skips_existing(tmp_path, monkeypatch):
    p = tmp_path / "x.tsv"
    p.write_text("data")

    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(frames.httpx, "get", boom)
    assert frames.download(p) == p
