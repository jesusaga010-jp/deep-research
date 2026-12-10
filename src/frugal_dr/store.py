"""Per-investigation memory on SQLite: FTS5 (BM25) + sqlite-vec (cosine), fused by rank.

Two layers (Proposal A): ``evidence`` (chunks of read pages, each with an ID like ``E12``) and
``atom`` (verified sub-answers). Memory lives for one investigation only.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sqlite_vec

from frugal_dr.config import EMBED_DIM

EmbedFn = Callable[[list[str]], np.ndarray]

_FTS_TOKEN = re.compile(r"[A-Za-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "from",
        "as",
        "that",
        "this",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "how",
        "why",
        "did",
        "does",
        "do",
        "it",
        "its",
        "their",
        "his",
        "her",
        "than",
        "then",
    ]
)


def fts_query(text: str, max_terms: int = 24) -> str:
    """Turn free text into a safe FTS5 OR-query of quoted terms (stop words removed)."""
    terms: list[str] = []
    for t in _FTS_TOKEN.findall(text.lower()):
        if t not in _STOP and t not in terms:
            terms.append(t)
    return " OR ".join(f'"{t}"' for t in terms[:max_terms])


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion of several ranked id lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


@dataclass
class Evidence:
    id: int
    url: str
    title: str
    text: str
    score: float = 0.0

    @property
    def eid(self) -> str:
        return f"E{self.id}"


@dataclass
class Atom:
    id: int
    question: str
    answer: str
    evidence_ids: list[str]
    confidence: float
    similarity: float = 0.0


class MemoryStore:
    """Evidence and atom layers with hybrid retrieval."""

    def __init__(self, embed: EmbedFn, path: str = ":memory:", use_vectors: bool = True) -> None:
        self.embed = embed
        self.use_vectors = use_vectors
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.executescript(
            f"""
            CREATE TABLE source (url TEXT PRIMARY KEY, title TEXT, novelty INTEGER);
            CREATE TABLE evidence (id INTEGER PRIMARY KEY, url TEXT, title TEXT, text TEXT);
            CREATE VIRTUAL TABLE evidence_fts USING fts5(text, tokenize='unicode61 remove_diacritics 2');
            CREATE VIRTUAL TABLE evidence_vec USING vec0(embedding float[{EMBED_DIM}] distance_metric=cosine);
            CREATE TABLE atom (id INTEGER PRIMARY KEY, question TEXT, answer TEXT, evidence TEXT, confidence REAL);
            CREATE VIRTUAL TABLE atom_fts USING fts5(question, tokenize='unicode61 remove_diacritics 2');
            CREATE VIRTUAL TABLE atom_vec USING vec0(embedding float[{EMBED_DIM}] distance_metric=cosine);
            """
        )

    # ---------------------------------------------------------------- writes
    def has_source(self, url: str) -> bool:
        return self.db.execute("SELECT 1 FROM source WHERE url=?", (url,)).fetchone() is not None

    def add_source(self, url: str, title: str, chunks: list[str]) -> list[int]:
        """Store a page's chunks as evidence units; returns their numeric IDs."""
        if self.has_source(url) or not chunks:
            return []
        self.db.execute("INSERT INTO source VALUES (?,?,?)", (url, title, len(chunks)))
        ids: list[int] = []
        for ch in chunks:
            cur = self.db.execute(
                "INSERT INTO evidence (url, title, text) VALUES (?,?,?)", (url, title, ch)
            )
            ids.append(int(cur.lastrowid))
            self.db.execute("INSERT INTO evidence_fts (rowid, text) VALUES (?,?)", (ids[-1], ch))
        if self.use_vectors:
            vecs = self.embed([f"{title}\n{c}" for c in chunks])
            self.db.executemany(
                "INSERT INTO evidence_vec (rowid, embedding) VALUES (?,?)",
                [(i, v.astype(np.float32).tobytes()) for i, v in zip(ids, vecs, strict=True)],
            )
        self.db.commit()
        return ids

    def add_atom(
        self, question: str, answer: str, evidence_ids: list[str], confidence: float
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO atom (question, answer, evidence, confidence) VALUES (?,?,?,?)",
            (question, answer, ",".join(evidence_ids), confidence),
        )
        aid = int(cur.lastrowid)
        self.db.execute("INSERT INTO atom_fts (rowid, question) VALUES (?,?)", (aid, question))
        if self.use_vectors:
            vec = self.embed([question])[0]
            self.db.execute(
                "INSERT INTO atom_vec (rowid, embedding) VALUES (?,?)",
                (aid, vec.astype(np.float32).tobytes()),
            )
        self.db.commit()
        return aid

    # ----------------------------------------------------------------- reads
    def get_evidence(self, eid: str) -> Evidence | None:
        m = re.fullmatch(r"E(\d+)", eid.strip())
        if not m:
            return None
        row = self.db.execute(
            "SELECT id, url, title, text FROM evidence WHERE id=?", (int(m.group(1)),)
        ).fetchone()
        return Evidence(*row) if row else None

    def n_evidence(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]

    def _bm25(self, table: str, query: str, k: int) -> list[int]:
        q = fts_query(query)
        if not q:
            return []
        rows = self.db.execute(
            f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}) LIMIT ?",
            (q, k),
        ).fetchall()
        return [r[0] for r in rows]

    def _knn(self, table: str, vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        rows = self.db.execute(
            f"SELECT rowid, distance FROM {table} WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (vec.astype(np.float32).tobytes(), k),
        ).fetchall()
        return [(r[0], 1.0 - float(r[1])) for r in rows]

    def search_evidence(
        self, query: str, k: int = 8, urls: list[str] | None = None, pool: int = 40
    ) -> list[Evidence]:
        """Hybrid retrieval (BM25 + cosine, RRF). Optionally restricted to some URLs."""
        if urls is not None:  # filtering happens after ranking, so rank everything
            pool = min(4096, max(pool, self.n_evidence()))
        lex = self._bm25("evidence_fts", query, pool)
        rankings = [lex]
        if self.use_vectors and self.n_evidence():
            qv = self.embed([query])[0]
            rankings.append([i for i, _ in self._knn("evidence_vec", qv, pool)])
        scores = rrf(rankings)
        out: list[Evidence] = []
        for doc_id, score in sorted(scores.items(), key=lambda x: -x[1]):
            ev = self.get_evidence(f"E{doc_id}")
            if ev is None or (urls is not None and ev.url not in urls):
                continue
            ev.score = score
            out.append(ev)
            if len(out) >= k:
                break
        return out

    def find_atom(self, question: str, min_cosine: float = 0.85) -> Atom | None:
        """Most similar verified atom, if its cosine similarity clears ``min_cosine``.

        Lexical-only mode (no vectors) requires a BM25 hit plus high term overlap instead.
        """
        if not self.db.execute("SELECT COUNT(*) FROM atom").fetchone()[0]:
            return None
        if self.use_vectors:
            hits = self._knn("atom_vec", self.embed([question])[0], 1)
            if not hits or hits[0][1] < min_cosine:
                return None
            aid, sim = hits[0]
        else:
            ids = self._bm25("atom_fts", question, 1)
            if not ids:
                return None
            aid = ids[0]
            q_terms = set(fts_query(question).split(" OR "))
            row_q = self.db.execute("SELECT question FROM atom WHERE id=?", (aid,)).fetchone()[0]
            a_terms = set(fts_query(row_q).split(" OR "))
            sim = len(q_terms & a_terms) / max(1, len(q_terms | a_terms))
            if sim < min_cosine:
                return None
        row = self.db.execute(
            "SELECT id, question, answer, evidence, confidence FROM atom WHERE id=?", (aid,)
        ).fetchone()
        return Atom(row[0], row[1], row[2], [e for e in row[3].split(",") if e], row[4], sim)

    def atoms(self) -> list[Atom]:
        rows = self.db.execute(
            "SELECT id, question, answer, evidence, confidence FROM atom ORDER BY id"
        ).fetchall()
        return [Atom(r[0], r[1], r[2], [e for e in r[3].split(",") if e], r[4]) for r in rows]

    def close(self) -> None:
        self.db.close()
