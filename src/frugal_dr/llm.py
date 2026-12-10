"""DeepInfra (OpenAI-compatible) chat and embedding client with caching and cost accounting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from frugal_dr import meter
from frugal_dr.cache import Cache, make_key
from frugal_dr.config import DEEPINFRA_BASE_URL, EMBED_DIM, EMBED_MODEL, LOCAL_EMBED_MODEL, env
from frugal_dr.costs import Ledger, llm_cost
from frugal_dr.parsing import extract_json

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The provider failed after retries."""


@dataclass
class ChatResult:
    text: str
    usage: dict[str, Any]
    cost: float
    seconds: float
    cached: bool


def truncate_renorm(vec: list[float] | np.ndarray, dim: int = EMBED_DIM) -> np.ndarray:
    """Matryoshka truncation to ``dim`` followed by L2 re-normalisation."""
    v = np.asarray(vec, dtype=np.float32)[:dim]
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


class LLMClient:
    """Thin client over DeepInfra's OpenAI-compatible API.

    Every response is cached by request payload; the ledger records only real (non-cached)
    calls and blocks paid calls once the budget stop threshold is reached.
    """

    def __init__(
        self,
        cache: Cache,
        ledger: Ledger,
        api_key: str | None = None,
        base_url: str = DEEPINFRA_BASE_URL,
        timeout: float = 180.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cache = cache
        self.ledger = ledger
        self.api_key = api_key or env("DEEPINFRA_API_KEY")
        self.base_url = base_url
        self.max_retries = max_retries
        self._http = httpx.Client(timeout=timeout, transport=transport)

    # ------------------------------------------------------------------ chat
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1500,
        temperature: float = 0.0,
        json_mode: bool = False,
        reasoning: bool = False,
    ) -> ChatResult:
        """One chat completion. Reasoning ("thinking") is off unless requested."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if not reasoning:
            payload["reasoning_effort"] = "none"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        key = make_key(payload)
        hit = self.cache.get("chat", key)
        if hit is not None:
            res = ChatResult(hit["text"], hit["usage"], hit["cost"], hit["seconds"], True)
            meter.current().add_llm(model, res.usage, res.cost, res.seconds, cached=True)
            return res

        self.ledger.check("deepinfra")
        data, seconds = self._post("/chat/completions", payload)
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        cost = llm_cost(model, usage)
        self.ledger.record(
            "deepinfra",
            model,
            cost,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            provider_estimated_cost=usage.get("estimated_cost"),
        )
        self.cache.set(
            "chat",
            key,
            {
                "text": text,
                "usage": usage,
                "cost": cost,
                "seconds": seconds,
                "finish_reason": choice.get("finish_reason"),
            },
        )
        meter.current().add_llm(model, usage, cost, seconds, cached=False)
        return ChatResult(text, usage, cost, seconds, False)

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        schema: type[T],
        *,
        max_tokens: int = 1500,
        attempts: int = 2,
    ) -> T:
        """Chat in JSON mode and validate against a Pydantic schema, retrying with the error."""
        msgs = list(messages)
        last_err: Exception | None = None
        for attempt in range(attempts):
            res = self.chat(
                model,
                msgs,
                max_tokens=max_tokens * (2**attempt),  # truncated JSON gets more room on retry
                json_mode=True,
                temperature=0.0 + 0.2 * attempt,
            )
            try:
                return schema.model_validate(extract_json(res.text))
            except (ValueError, ValidationError) as err:
                last_err = err
                msgs = list(messages) + [
                    {"role": "assistant", "content": res.text[:4000]},
                    {
                        "role": "user",
                        "content": f"Your output was invalid ({str(err)[:300]}). "
                        "Return only valid JSON matching the requested format.",
                    },
                ]
        raise LLMError(f"invalid JSON after {attempts} attempts: {last_err}")

    # ------------------------------------------------------------- embedding
    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed texts with Qwen3-Embedding-8B, truncated to 1024 dims and re-normalised.

        Falls back to the local Ollama model if DeepInfra fails. Vectors are cached per text.
        """
        out: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            hit = self.cache.get("embed", make_key([EMBED_MODEL, t]))
            if hit is not None:
                out[i] = np.asarray(hit, dtype=np.float32)
                meter.current().add_embed(0, 0.0, cached=True)
            else:
                missing.append(i)
        for start in range(0, len(missing), batch_size):
            idx = missing[start : start + batch_size]
            batch = [texts[i] for i in idx]
            try:
                vecs, _ = self._embed_remote(batch)
            except LLMError:
                vecs = self._embed_local(batch)
            for i, v in zip(idx, vecs, strict=True):
                out[i] = v
                self.cache.set("embed", make_key([EMBED_MODEL, texts[i]]), v.tolist())
        return np.vstack(out) if out else np.zeros((0, EMBED_DIM), dtype=np.float32)

    def _embed_remote(self, batch: list[str]) -> tuple[list[np.ndarray], int]:
        self.ledger.check("deepinfra")
        payload = {"model": EMBED_MODEL, "input": [t[:24000] for t in batch]}
        data, _ = self._post("/embeddings", payload)
        tokens = int((data.get("usage") or {}).get("prompt_tokens") or 0)
        cost = llm_cost(EMBED_MODEL, {"prompt_tokens": tokens})
        self.ledger.record("deepinfra", EMBED_MODEL, cost, prompt_tokens=tokens)
        meter.current().add_embed(tokens, cost, cached=False)
        rows = sorted(data["data"], key=lambda r: r["index"])
        return [truncate_renorm(r["embedding"]) for r in rows], tokens

    def _embed_local(self, batch: list[str]) -> list[np.ndarray]:
        """Fallback: local Ollama embedding (different vector space; used only if remote fails)."""
        r = self._http.post(
            "http://localhost:11434/api/embed",
            json={"model": LOCAL_EMBED_MODEL, "input": batch},
            timeout=600,
        )
        r.raise_for_status()
        return [truncate_renorm(v) for v in r.json()["embeddings"]]

    # ---------------------------------------------------------------- http
    def _post(self, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if not self.api_key:
            raise LLMError("DEEPINFRA_API_KEY is not set")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = 2.0
        last: str = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                r = self._http.post(self.base_url + path, json=payload, headers=headers)
                if r.status_code == 200:
                    return r.json(), time.monotonic() - t0
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    break
            except httpx.HTTPError as err:
                last = f"{type(err).__name__}: {err}"
            if attempt < self.max_retries:
                time.sleep(delay)
                delay *= 2
        raise LLMError(f"DeepInfra {path} failed: {last}")
