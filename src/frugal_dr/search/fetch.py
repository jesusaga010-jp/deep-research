"""Page reading with trafilatura (cached), plus chunking for the evidence store."""

from __future__ import annotations

import re
import warnings

import httpx

with warnings.catch_warnings():  # urllib3 warns about optional SOCKS support on import
    warnings.simplefilter("ignore")
    import trafilatura

from frugal_dr import meter
from frugal_dr.cache import Cache, make_key
from frugal_dr.config import CACHE_DIR, RATE_LIMITS
from frugal_dr.ratelimit import RateLimiter

USER_AGENT = "Mozilla/5.0 (compatible; frugal-deep-research/1.0; research bot)"


class PageFetcher:
    """Download a URL and extract its main text with trafilatura. Failures return ``""``."""

    def __init__(
        self, cache: Cache, timeout: float = 20.0, transport: httpx.BaseTransport | None = None
    ):
        self.cache = cache
        self.http = httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        self.limiter = RateLimiter("fetch", RATE_LIMITS["fetch"], CACHE_DIR)

    def fetch(self, url: str, max_chars: int = 60000) -> str:
        key = make_key(["fetch", url])
        hit = self.cache.get("fetch", key)
        if hit is not None:
            meter.current().add_fetch(cached=True)
            return hit["text"][:max_chars]
        text = ""
        self.limiter.acquire()
        try:
            r = self.http.get(url)
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ("html" in ctype or "xml" in ctype or not ctype):
                text = (
                    trafilatura.extract(
                        r.text, include_comments=False, include_tables=True, favor_recall=True
                    )
                    or ""
                )
        except httpx.HTTPError:
            text = ""
        self.cache.set("fetch", key, {"text": text})
        meter.current().add_fetch(cached=False)
        return text[:max_chars]


def chunk_text(text: str, target_chars: int = 1200, overlap_chars: int = 150) -> list[str]:
    """Split text into ~``target_chars`` chunks on paragraph/sentence boundaries with overlap."""
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    pieces: list[str] = []
    for p in paras:
        if len(p) <= target_chars:
            pieces.append(p)
        else:
            pieces.extend(s for s in re.split(r"(?<=[.!?])\s+", p) if s)
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        while len(piece) > target_chars:  # hard split of very long sentences/tables
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(piece[:target_chars])
            piece = piece[target_chars - overlap_chars :]
        if cur and len(cur) + 1 + len(piece) > target_chars:
            chunks.append(cur)
            tail = cur[-overlap_chars:] if overlap_chars else ""
            cur = (tail + " " + piece).strip() if tail else piece
        else:
            cur = (cur + "\n" + piece).strip() if cur else piece
    if cur:
        chunks.append(cur)
    return chunks
