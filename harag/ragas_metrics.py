"""RAGAS faithfulness and answer relevancy (Es et al., 2024), used for the confidence score (Section 4.5.2) and for
the comparative evaluation (RQ2).

  faithfulness      = supported statements / total extracted statements          (0..1)
  answer relevancy  = (1/n) * sum_i cos(E(q), E(q_i)), q_i generated from the answer; 0 if noncommittal

Back-ends (config `ragas.backend`):
  library   the official RAGAS package, with Qwen2.5-7B-Instruct through Ollama (langchain-ollama) and E5-base-v2
            embeddings ("query: " prefix for questions). Thesis configuration, subject to the pilot.
  builtin   the same definitions implemented directly with our LLM client and embedder. Used offline, and as the
            documented fallback if the pilot shows that the RAGAS package does not work with the local model.

Both return (score or None, details); None means the metric could not be computed (for example the model returned
unparseable output) and is reported as a missing value, never silently replaced.
"""
from __future__ import annotations

import asyncio
import math

import numpy as np

from . import prompts
from .textutils import is_abstention, strip_citations


class BuiltinRagas:
    name = "builtin"

    def __init__(self, llm, embedder, n_questions: int = 3) -> None:
        self.llm, self.embedder, self.n = llm, embedder, n_questions

    def faithfulness(self, question: str, answer: str, contexts: list[str]) -> tuple[float | None, dict]:
        clean = strip_citations(answer)
        if not clean:
            return None, {"error": "empty answer"}
        data = self.llm.chat_json(
            [{"role": "system", "content": prompts.RAGAS_STATEMENTS_SYSTEM},
             {"role": "user", "content": prompts.RAGAS_STATEMENTS_USER.format(question=question, answer=clean)}],
            task="ragas_statements", meta={"question": question, "answer": answer})
        statements = [str(s).strip() for s in data.get("statements", []) if str(s).strip()]
        if not statements:
            return None, {"error": "no statements extracted"}
        data = self.llm.chat_json(
            [{"role": "system", "content": prompts.RAGAS_VERDICTS_SYSTEM},
             {"role": "user", "content": prompts.RAGAS_VERDICTS_USER.format(
                 context="\n\n".join(contexts), statements=prompts.format_numbered(statements))}],
            task="ragas_verdicts", meta={"claims": statements, "contexts": contexts})
        verdicts = {}
        for v in data.get("verdicts", []) if isinstance(data.get("verdicts"), list) else []:
            try:
                raw = v.get("verdict", v.get("label"))
                verdicts[int(v.get("id"))] = 1 if str(raw).strip().lower() in ("1", "supported", "yes", "true") else 0
            except (TypeError, ValueError, AttributeError):
                continue
        if not verdicts:
            return None, {"error": "verdicts could not be parsed", "statements": statements}
        values = [verdicts.get(i, 0) for i in range(1, len(statements) + 1)]
        return float(np.mean(values)), {"statements": statements, "verdicts": values}

    def answer_relevancy(self, question: str, answer: str) -> tuple[float | None, dict]:
        clean = strip_citations(answer)
        if not clean:
            return None, {"error": "empty answer"}
        data = self.llm.chat_json(
            [{"role": "system", "content": prompts.RELEVANCY_SYSTEM.format(n=self.n)},
             {"role": "user", "content": prompts.RELEVANCY_USER.format(answer=clean)}],
            task="relevancy_questions", meta={"answer": answer, "question": question})
        generated = [str(q).strip() for q in data.get("questions", []) if str(q).strip()][: self.n]
        noncommittal = str(data.get("noncommittal", 0)).strip() in ("1", "true", "True") or is_abstention(answer)
        if not generated:
            return (0.0 if noncommittal else None), {"error": "no questions generated", "noncommittal": noncommittal}
        vecs = self.embedder.embed([question] + generated, "query")
        sims = [float(vecs[0] @ v) for v in vecs[1:]]
        score = float(np.mean(sims)) * (0 if noncommittal else 1)
        return score, {"generated_questions": generated, "similarities": sims, "noncommittal": noncommittal}


class _E5LangchainEmbeddings:
    """LangChain-compatible embeddings for RAGAS answer relevancy: question and generated questions both get the
    E5 "query: " prefix (symmetric question-question similarity)."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed([text], "query")[0].tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.embedder.embed(texts, "query")]

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class LibraryRagas:
    """Official RAGAS package (ragas 0.2.x-0.3.x single-turn metric API; pinned in requirements-ragas.txt)."""

    name = "library"

    def __init__(self, llm_cfg: dict, embedder, timeout: int = 900, n_questions: int = 3) -> None:
        try:
            from langchain_core.embeddings import Embeddings
            from langchain_ollama import ChatOllama
            from ragas.dataset_schema import SingleTurnSample
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import Faithfulness, ResponseRelevancy
            from ragas.run_config import RunConfig
        except ImportError as exc:
            raise RuntimeError(f"RAGAS library back-end unavailable ({exc}). Install requirements-ragas.txt, "
                               "or set ragas.backend: builtin") from exc

        class E5(_E5LangchainEmbeddings, Embeddings):  # our methods first, so the ABC's abstract ones are overridden
            pass

        chat = ChatOllama(model=llm_cfg["model"], base_url=llm_cfg.get("base_url", "http://localhost:11434"),
                          temperature=float(llm_cfg.get("temperature", 0)), seed=int(llm_cfg.get("seed", 42)),
                          num_ctx=int(llm_cfg.get("num_ctx", 4096)),
                          num_predict=int((llm_cfg.get("max_tokens") or {}).get("ragas", 1024)))
        self._Sample = SingleTurnSample
        llm = LangchainLLMWrapper(chat)
        run_config = RunConfig(timeout=timeout, max_retries=3)
        self.faith = Faithfulness(llm=llm)
        self.relevancy = ResponseRelevancy(llm=llm, embeddings=LangchainEmbeddingsWrapper(E5(embedder)),
                                           strictness=n_questions)
        for m in (self.faith, self.relevancy):
            m.init(run_config)

    @staticmethod
    def _run(coro):
        try:
            return asyncio.run(coro)
        except RuntimeError:  # an event loop is already running (e.g. inside Streamlit)
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

    def _score(self, metric, sample) -> tuple[float | None, dict]:
        try:
            value = float(self._run(metric.single_turn_ascore(sample)))
        except Exception as exc:  # noqa: BLE001  (RAGAS raises many kinds of errors on unparseable output)
            return None, {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if math.isnan(value):
            return None, {"error": "RAGAS returned NaN"}
        return value, {}

    def faithfulness(self, question: str, answer: str, contexts: list[str]) -> tuple[float | None, dict]:
        return self._score(self.faith, self._Sample(user_input=question, response=strip_citations(answer),
                                                     retrieved_contexts=contexts))

    def answer_relevancy(self, question: str, answer: str) -> tuple[float | None, dict]:
        return self._score(self.relevancy, self._Sample(user_input=question, response=strip_citations(answer)))


def build_ragas(settings, llm, embedder):
    cfg = settings.get("ragas", {}) or {}
    backend = cfg.get("backend", "library")
    if backend == "builtin" or settings["llm"].get("provider") == "demo":
        return BuiltinRagas(llm, embedder, int(cfg.get("n_questions", 3)))
    if backend == "library":
        if settings["llm"].get("provider") != "ollama":
            raise RuntimeError("ragas.backend: library is wired for Ollama; use builtin for other providers")
        return LibraryRagas(settings["llm"], embedder, int(cfg.get("timeout", 900)), int(cfg.get("n_questions", 3)))
    raise ValueError(f"Unknown ragas backend: {backend}")
