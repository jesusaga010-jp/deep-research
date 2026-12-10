"""Layer 2 of Proposal B: atomic notes (A-Mem style) with Mem0-style operations.

Notes live in the same per-investigation SQLite file as the evidence layer. Updates never
overwrite: the old version is marked ``invalid`` and a new version is inserted (Mem0 keeps
obsolete relations as invalid instead of deleting them).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from frugal_dr.config import EMBED_DIM
from frugal_dr.store import MemoryStore, rrf


@dataclass
class Note:
    id: int
    content: str
    keywords: list[str]
    evidence_ids: list[str]
    section: str
    links: list[int] = field(default_factory=list)
    score: float = 0.0

    @property
    def nid(self) -> str:
        return f"N{self.id}"


class NoteStore(MemoryStore):
    """MemoryStore plus a note layer (FTS5 + vectors + links)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.db.executescript(
            f"""
            CREATE TABLE note (id INTEGER PRIMARY KEY, content TEXT, keywords TEXT,
                               evidence TEXT, section TEXT, valid INTEGER DEFAULT 1,
                               replaces INTEGER);
            CREATE VIRTUAL TABLE note_fts USING fts5(content, keywords,
                               tokenize='unicode61 remove_diacritics 2');
            CREATE VIRTUAL TABLE note_vec USING vec0(embedding float[{EMBED_DIM}] distance_metric=cosine);
            CREATE TABLE note_link (a INTEGER, b INTEGER, PRIMARY KEY (a, b));
            """
        )

    def add_note(
        self,
        content: str,
        keywords: list[str],
        evidence_ids: list[str],
        section: str = "",
        replaces: int | None = None,
        link_min_cosine: float = 0.6,
        max_links: int = 3,
    ) -> int:
        """Insert a note (optionally superseding ``replaces``) and link it to similar notes."""
        if replaces is not None:
            self.db.execute("UPDATE note SET valid=0 WHERE id=?", (replaces,))
        cur = self.db.execute(
            "INSERT INTO note (content, keywords, evidence, section, replaces) VALUES (?,?,?,?,?)",
            (content, ",".join(keywords), ",".join(evidence_ids), section, replaces),
        )
        nid = int(cur.lastrowid)
        self.db.execute(
            "INSERT INTO note_fts (rowid, content, keywords) VALUES (?,?,?)",
            (nid, content, " ".join(keywords)),
        )
        if self.use_vectors:
            vec = self.embed([content])[0].astype(np.float32)
            for other, sim in self._knn("note_vec", vec, max_links + 1):
                if sim >= link_min_cosine and self._valid(other):
                    self.db.execute("INSERT OR IGNORE INTO note_link VALUES (?,?)", (nid, other))
                    self.db.execute("INSERT OR IGNORE INTO note_link VALUES (?,?)", (other, nid))
            self.db.execute(
                "INSERT INTO note_vec (rowid, embedding) VALUES (?,?)", (nid, vec.tobytes())
            )
        self.db.commit()
        return nid

    def _valid(self, nid: int) -> bool:
        row = self.db.execute("SELECT valid FROM note WHERE id=?", (nid,)).fetchone()
        return bool(row and row[0])

    def get_note(self, nid: int) -> Note | None:
        row = self.db.execute(
            "SELECT id, content, keywords, evidence, section FROM note WHERE id=? AND valid=1",
            (nid,),
        ).fetchone()
        if not row:
            return None
        links = [r[0] for r in self.db.execute("SELECT b FROM note_link WHERE a=?", (nid,))]
        return Note(
            row[0],
            row[1],
            [k for k in row[2].split(",") if k],
            [e for e in row[3].split(",") if e],
            row[4],
            links,
        )

    def notes(self) -> list[Note]:
        ids = [r[0] for r in self.db.execute("SELECT id FROM note WHERE valid=1 ORDER BY id")]
        return [n for n in (self.get_note(i) for i in ids) if n]

    def search_notes(self, query: str, k: int = 8, pool: int = 40) -> list[Note]:
        """Hybrid (BM25 + cosine, RRF) retrieval over valid notes."""
        rankings = [self._bm25("note_fts", query, pool)]
        if self.use_vectors and self.db.execute("SELECT COUNT(*) FROM note").fetchone()[0]:
            qv = self.embed([query])[0]
            rankings.append([i for i, _ in self._knn("note_vec", qv, pool)])
        out: list[Note] = []
        for nid, score in sorted(rrf(rankings).items(), key=lambda x: -x[1]):
            note = self.get_note(nid)
            if note:
                note.score = score
                out.append(note)
            if len(out) >= k:
                break
        return out
