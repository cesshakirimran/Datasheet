"""LLM clients.

`OllamaLLM` (thesis configuration) talks to Ollama's native /api/chat endpoint so that the context window
(`num_ctx`, 4,096 tokens), seed, temperature and per-task output limits (`num_predict`, 400 tokens for answers)
can be set. It warns when a prompt may exceed the context window, because Ollama silently truncates such prompts.

`OpenAICompatibleLLM` talks to any /v1/chat/completions server (OpenAI, vLLM, LM Studio, ...).

Both use only the standard library, cache every response in SQLite (reruns are identical and cheap) and record
latency and token usage per task, so the pilot can check feasibility and the experiment can report cost.

`DemoLLM` is a deterministic extractive test double for the offline profile and the unit tests. It injects
false details into some answers on purpose. Never report its numbers.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .textutils import ABSTAIN_TOKEN, content_tokens, numbers_in, split_sentences, strip_citations


@dataclass
class LLMStats:
    calls: int = 0              # calls that reached the model
    cached_calls: int = 0       # calls answered from the cache
    seconds: float = 0.0        # model latency (cached calls: latency measured when first computed)
    wall: float = 0.0           # real time spent inside chat() in this run
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def copy(self) -> "LLMStats":
        return LLMStats(**self.__dict__)

    def minus(self, other: "LLMStats") -> "LLMStats":
        return LLMStats(**{k: getattr(self, k) - getattr(other, k) for k in self.__dict__})


@dataclass
class TaskStats:
    calls: int = 0
    max_prompt_tokens: int = 0
    sum_prompt_tokens: int = 0
    max_completion_tokens: int = 0
    context_warnings: int = 0   # prompt + output limit above the context window
    json_failures: int = 0      # structured output that could not be parsed
    seconds: float = 0.0


class ResponseCache:
    def __init__(self, path: Path | None) -> None:
        self._lock = threading.Lock()
        self._conn = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT, "
                               "latency REAL, prompt_tokens INTEGER, completion_tokens INTEGER)")
            self._conn.commit()

    def get(self, key: str):
        if self._conn is None:
            return None
        with self._lock:
            return self._conn.execute("SELECT response, latency, prompt_tokens, completion_tokens FROM cache "
                                      "WHERE key=?", (key,)).fetchone()

    def put(self, key: str, response: str, latency: float, pt: int, ct: int) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)", (key, response, latency, pt, ct))
            self._conn.commit()


def parse_json(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating code fences and surrounding prose."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
            return value if isinstance(value, dict) else {"items": value}
        except json.JSONDecodeError:
            continue
    return {}


class BaseLLM:
    model: str = "base"
    num_ctx: int | None = None

    def __init__(self) -> None:
        self.stats = LLMStats()
        self.by_task: dict[str, TaskStats] = {}
        self.max_tokens_by_task: dict[str, int] = {}

    def _record(self, task: str, pt: int, ct: int, seconds: float, limit: int | None) -> None:
        t = self.by_task.setdefault(task or "other", TaskStats())
        t.calls += 1
        t.max_prompt_tokens = max(t.max_prompt_tokens, pt)
        t.sum_prompt_tokens += pt
        t.max_completion_tokens = max(t.max_completion_tokens, ct)
        t.seconds += seconds
        if self.num_ctx and pt and pt + (limit or 0) > self.num_ctx:
            t.context_warnings += 1

    def chat(self, messages: list[dict], *, task: str = "", meta: dict | None = None, json_mode: bool = False,
             max_tokens: int | None = None) -> str:
        raise NotImplementedError

    def chat_json(self, messages: list[dict], **kwargs) -> dict:
        data = parse_json(self.chat(messages, json_mode=True, **kwargs))
        if not data:
            self.by_task.setdefault(kwargs.get("task") or "other", TaskStats()).json_failures += 1
        return data

    def describe(self) -> dict:
        return {"model": self.model}


class _HTTPLLM(BaseLLM):
    """Shared caching, retry and accounting for HTTP back-ends."""

    def __init__(self, url: str, model: str, cache: ResponseCache | None, timeout: int, retries: int = 3,
                 api_key: str = "") -> None:
        super().__init__()
        self.url, self.model, self.timeout, self.retries, self.api_key = url, model, timeout, retries, api_key
        self.cache = cache or ResponseCache(None)

    def _payload(self, messages, json_mode, limit) -> dict:
        raise NotImplementedError

    def _parse(self, data: dict) -> tuple[str, int, int]:
        raise NotImplementedError

    def chat(self, messages, *, task="", meta=None, json_mode=False, max_tokens=None) -> str:
        limit = max_tokens or self.max_tokens_by_task.get(task) or self.max_tokens_by_task.get("default", 512)
        payload = self._payload(messages, json_mode, limit)
        key = hashlib.sha256(json.dumps({"url": self.url, **payload}, sort_keys=True).encode()).hexdigest()
        t0 = time.perf_counter()
        try:
            hit = self.cache.get(key)
            if hit is not None:
                text, latency, pt, ct = hit
                self.stats.cached_calls += 1
                self.stats.seconds += latency or 0.0
                self.stats.prompt_tokens += pt or 0
                self.stats.completion_tokens += ct or 0
                self._record(task, pt or 0, ct or 0, latency or 0.0, limit)
                return text
            text, latency, pt, ct = self._post(payload)
            self.stats.calls += 1
            self.stats.seconds += latency
            self.stats.prompt_tokens += pt
            self.stats.completion_tokens += ct
            self._record(task, pt, ct, latency, limit)
            self.cache.put(key, text, latency, pt, ct)
            return text
        finally:
            self.stats.wall += time.perf_counter() - t0

    def _post(self, payload: dict) -> tuple[str, float, int, int]:
        body = json.dumps(payload).encode()
        last: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.url, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                text, pt, ct = self._parse(data)
                return text, time.perf_counter() - t0, pt, ct
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                last = RuntimeError(f"HTTP {exc.code} from {self.url}: {detail}")
                if exc.code == 400 and "response_format" in payload:
                    payload.pop("response_format")
                    body = json.dumps(payload).encode()
                    continue
                if exc.code == 404 and "model" in detail.lower():
                    raise RuntimeError(f"Model '{self.model}' not found. Run: ollama pull {self.model}") from exc
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = RuntimeError(f"Cannot reach the LLM at {self.url}: {exc}. Is Ollama running?")
            time.sleep(2 ** attempt)
        raise last or RuntimeError("LLM call failed")


class OllamaLLM(_HTTPLLM):
    """Ollama native API: POST {base}/api/chat with options num_ctx, num_predict, temperature, seed."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.0, seed: int = 42, num_ctx: int = 4096,
                 max_tokens_by_task: dict | None = None, timeout: int = 600, cache: ResponseCache | None = None,
                 keep_alive: str = "30m") -> None:
        base = base_url.rstrip("/").removesuffix("/v1")
        super().__init__(base + "/api/chat", model, cache, timeout)
        self.base = base
        self.temperature, self.seed, self.num_ctx, self.keep_alive = temperature, seed, num_ctx, keep_alive
        self.max_tokens_by_task = dict(max_tokens_by_task or {})

    def _payload(self, messages, json_mode, limit) -> dict:
        p = {"model": self.model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
             "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                         "num_predict": limit}}
        if json_mode:
            p["format"] = "json"
        return p

    def _parse(self, data: dict) -> tuple[str, int, int]:
        return (data.get("message", {}).get("content") or "", int(data.get("prompt_eval_count") or 0),
                int(data.get("eval_count") or 0))

    def available_models(self) -> list[str]:
        with urllib.request.urlopen(self.base + "/api/tags", timeout=15) as resp:
            return [m["name"] for m in json.loads(resp.read()).get("models", [])]

    def describe(self) -> dict:
        return {"provider": "ollama", "model": self.model, "temperature": self.temperature, "seed": self.seed,
                "num_ctx": self.num_ctx, "max_tokens_by_task": self.max_tokens_by_task}


class OpenAICompatibleLLM(_HTTPLLM):
    def __init__(self, base_url: str, model: str, api_key: str = "", temperature: float = 0.0, seed: int = 42,
                 max_tokens_by_task: dict | None = None, json_mode: bool = True, timeout: int = 300,
                 cache: ResponseCache | None = None) -> None:
        super().__init__(base_url.rstrip("/") + "/chat/completions", model, cache, timeout, api_key=api_key)
        self.temperature, self.seed, self.supports_json_mode = temperature, seed, json_mode
        self.max_tokens_by_task = dict(max_tokens_by_task or {})

    def _payload(self, messages, json_mode, limit) -> dict:
        p = {"model": self.model, "messages": messages, "temperature": self.temperature, "seed": self.seed,
             "max_tokens": limit}
        if json_mode and self.supports_json_mode:
            p["response_format"] = {"type": "json_object"}
        return p

    def _parse(self, data: dict) -> tuple[str, int, int]:
        usage = data.get("usage") or {}
        return (data["choices"][0]["message"]["content"] or "", int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)))

    def describe(self) -> dict:
        return {"provider": "openai-compatible", "model": self.model, "temperature": self.temperature}


class DemoLLM(BaseLLM):
    """Deterministic extractive stand-in for an LLM (offline profile and tests only)."""

    model = "demo-extractive"

    def __init__(self, hallucination_rate: float = 0.35, seed: int = 42) -> None:
        super().__init__()
        self.hallucination_rate, self.seed = hallucination_rate, seed

    def _rand(self, text: str) -> float:
        return int(hashlib.sha256(f"{self.seed}|{text}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    def chat(self, messages, *, task="", meta=None, json_mode=False, max_tokens=None) -> str:
        self.stats.calls += 1
        meta = meta or {}
        self._record(task, sum(len(m["content"]) for m in messages) // 4, 0, 0.0, None)
        if task == "generate":
            return self._generate(meta["question"], meta["contexts"])
        if task in ("extract_claims", "ragas_statements"):
            key = "claims" if task == "extract_claims" else "statements"
            return json.dumps({key: split_sentences(strip_citations(meta["answer"]))})
        if task in ("verify_claims", "ragas_verdicts"):
            from .verifier import lexical_support

            items = meta["claims"]
            out = []
            for i, c in enumerate(items, start=1):
                s = lexical_support(c, meta["contexts"])
                label = "supported" if s >= 0.6 else ("contradicted" if numbers_in(c) and s == 0 else "unsupported")
                out.append({"id": i, "label": label, "reason": ""})
            return json.dumps({"verdicts": out})
        if task == "repair":
            bad = {strip_citations(c).lower() for c in meta["hallucinated"]}
            kept = [s for s in split_sentences(meta["answer"]) if strip_citations(s).lower() not in bad]
            return " ".join(kept) if kept else ABSTAIN_TOKEN
        if task == "relevancy_questions":
            sents = split_sentences(strip_citations(meta["answer"]))[:3]
            return json.dumps({"questions": [f"What does the help centre say about: {x}?" for x in sents],
                               "noncommittal": 0})
        return "ready"

    def _generate(self, question: str, contexts: list[str]) -> str:
        q = set(content_tokens(question))
        best = []
        for idx, ctx in enumerate(contexts, start=1):
            for sent in split_sentences(ctx.split("\n", 1)[-1]):
                toks = set(content_tokens(sent))
                if toks:
                    best.append((len(q & toks) / max(len(q), 1), idx, sent))
        best.sort(key=lambda t: -t[0])
        if not best or best[0][0] < 0.34:
            return ABSTAIN_TOKEN
        top = best[0]
        answer = [f"{top[2].rstrip('.')}. [{top[1]}]"]
        if len(best) > 1 and best[1][0] >= 0.75 * top[0] and best[1][2] != top[2]:
            answer.append(f"{best[1][2].rstrip('.')}. [{best[1][1]}]")
        p = self.hallucination_rate if top[0] >= 0.6 else min(1.0, 2 * self.hallucination_rate)
        if self._rand(question) < p:
            nums = sorted(numbers_in(strip_citations(answer[0])), key=len, reverse=True)
            if nums and self._rand(question + "n") < 0.7:
                n = nums[0]
                new = str(int(float(n)) + 5) if "." not in n else f"{float(n) * 2:.2f}"
                answer[0] = re.sub(rf"(?<![\d.]){re.escape(n)}(?![\d.])", new, answer[0], count=1)
            else:
                answer.append("This also applies to enterprise accounts after a 45-day waiting period. [1]")
        return " ".join(answer)


def build_llm(cfg: dict, cache_path: Path | None, seed: int = 42) -> BaseLLM:
    provider = cfg.get("provider", "ollama")
    limits = cfg.get("max_tokens", {}) or {}
    if provider == "demo":
        return DemoLLM(cfg.get("hallucination_rate", 0.35), seed)
    if provider == "ollama":
        llm = OllamaLLM(cfg.get("base_url", "http://localhost:11434"), cfg["model"], float(cfg.get("temperature", 0)),
                        int(cfg.get("seed", seed)), int(cfg.get("num_ctx", 4096)), limits,
                        int(cfg.get("timeout", 600)), ResponseCache(cache_path), cfg.get("keep_alive", "30m"))
        return llm
    if provider == "openai-compatible":
        return OpenAICompatibleLLM(cfg["base_url"], cfg["model"], cfg.get("api_key", ""),
                                   float(cfg.get("temperature", 0)), int(cfg.get("seed", seed)), limits,
                                   bool(cfg.get("json_mode", True)), int(cfg.get("timeout", 300)),
                                   ResponseCache(cache_path))
    raise ValueError(f"Unknown LLM provider: {provider}")
