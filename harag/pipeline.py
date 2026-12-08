"""The two pipelines compared in the thesis (Section 4.3).

Baseline RAG
    query -> E5 query embedding -> ChromaDB top-5 dense retrieval -> Qwen2.5 answer (simple evidence-based prompt)

Hallucination-aware RAG (same retrieved context, same initial answer)
    -> claim extraction -> claim-level verification against the retrieved context (LLM-as-a-judge)
    -> if any claim is unsupported or contradicted: one generative repair attempt
       -> one post-repair verification pass (recorded; no further repair)
    -> composite confidence C = (RR + SS + F + AR) / 4 for the final response
    -> output: final response + source article references + confidence

There is no abstention gate: a low C is reported, never used to withhold an answer.

`run(..., evaluate_baseline=True)` also computes RAGAS F and AR for the baseline answer (needed for RQ2). This is
evaluation work and is excluded from the baseline's latency.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import prompts
from .confidence import score as confidence_score
from .config import Settings
from .embeddings import build_embedder
from .llm import LLMStats, build_llm
from .ragas_metrics import build_ragas
from .textutils import is_abstention
from .vectorstore import Hit, load_index
from .verifier import ClaimExtractor, Verification, build_verifier


@dataclass
class Stage:
    """Collects wall time and LLM usage per pipeline stage."""
    llm: object
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)

    def run(self, name: str, fn, *args, **kwargs):
        before = self.llm.stats.copy()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        self.timings[name] = round(self.timings.get(name, 0.0) + time.perf_counter() - t0, 4)
        d: LLMStats = self.llm.stats.minus(before)
        u = self.usage.setdefault(name, {"llm_calls": 0, "cached_calls": 0, "prompt_tokens": 0,
                                         "completion_tokens": 0, "model_seconds": 0.0})
        u["llm_calls"] += d.calls
        u["cached_calls"] += d.cached_calls
        u["prompt_tokens"] += d.prompt_tokens
        u["completion_tokens"] += d.completion_tokens
        u["model_seconds"] = round(u["model_seconds"] + d.seconds, 4)
        return out


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer or "") for n in grp.split(",")}


def source_references(answer: str, hits: list[Hit]) -> list[dict]:
    """Help-centre articles behind the answer: the cited passages' articles, or all retrieved articles if the
    answer cites none. One entry per article, in retrieval order."""
    cited = cited_numbers(answer)
    chosen = [h for i, h in enumerate(hits, start=1) if i in cited] or hits
    out, seen = [], set()
    for h in chosen:
        if h.chunk.doc_id in seen:
            continue
        seen.add(h.chunk.doc_id)
        out.append({"doc_id": h.chunk.doc_id, "title": h.chunk.title, "url": h.chunk.url})
    return out


class HallucinationAwareRAG:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = build_embedder(settings["embeddings"])
        self.store = load_index(settings.path("index_dir"), self.embedder, settings.get("vector_store", {}))
        self.llm = build_llm(settings["llm"], settings.path("cache_path") if settings.get("cache_path") else None,
                             settings.get("seed", 42))
        ver = settings.get("verification", {})
        self.extractor = ClaimExtractor(self.llm, ver.get("claim_extraction", "llm"))
        self.verifier = build_verifier(ver, self.llm)
        self.post_repair_verification = bool(ver.get("post_repair_verification", True))
        self.ragas = build_ragas(settings, self.llm, self.embedder)
        self.top_k = int(settings.get("retrieval", {}).get("top_k", 5))

    # ---------------------------------------------------------------- steps
    def retrieve(self, question: str) -> list[Hit]:
        return self.store.search(self.embedder.embed([question], "query")[0], self.top_k)

    @staticmethod
    def _context(hits: list[Hit]) -> tuple[list[str], list[str]]:
        return [h.chunk.text for h in hits], [h.chunk.title for h in hits]

    def generate(self, question: str, hits: list[Hit]) -> str:
        texts, titles = self._context(hits)
        return self.llm.chat(
            [{"role": "system", "content": prompts.GENERATE_SYSTEM},
             {"role": "user", "content": prompts.GENERATE_USER.format(
                 context=prompts.format_context(texts, titles), question=question)}],
            task="generate", meta={"question": question, "contexts": [f"{t}\n{x}" for t, x in zip(titles, texts)]},
        ).strip()

    def verify(self, question: str, answer: str, hits: list[Hit], prefix: str) -> Verification:
        texts, titles = self._context(hits)
        claims = self.extractor.extract(question, answer)
        return self.verifier.verify(claims, texts, titles, id_prefix=prefix)

    def repair(self, question: str, answer: str, hits: list[Hit], verification: Verification) -> str:
        texts, titles = self._context(hits)
        hallucinated = [f"{c.claim} ({c.label})" for c in verification.hallucinated]
        out = self.llm.chat(
            [{"role": "system", "content": prompts.REPAIR_SYSTEM},
             {"role": "user", "content": prompts.REPAIR_USER.format(
                 context=prompts.format_context(texts, titles), question=question, answer=answer,
                 hallucinated="\n".join(f"- {h}" for h in hallucinated))}],
            task="repair", meta={"question": question, "answer": answer,
                                 "hallucinated": [c.claim for c in verification.hallucinated]},
        ).strip()
        return out or prompts.NOT_FOUND

    def ragas_scores(self, question: str, answer: str, hits: list[Hit]) -> dict:
        texts, _ = self._context(hits)
        f, f_det = self.ragas.faithfulness(question, answer, texts)
        ar, ar_det = self.ragas.answer_relevancy(question, answer)
        return {"F": f, "AR": ar, "faithfulness_details": f_det, "relevancy_details": ar_det,
                "backend": self.ragas.name}

    # ---------------------------------------------------------------- full run
    def run(self, question: str, *, query_id: str = "", evaluate_baseline: bool = False,
            hallucination_aware: bool = True) -> dict:
        st = Stage(self.llm)
        hits = st.run("retrieval", self.retrieve, question)
        initial = st.run("generation", self.generate, question, hits)
        record = {
            "query_id": query_id, "query": question,
            "retrieved": [h.to_dict() for h in hits],
            "initial_answer": initial,
            "baseline": {"final_answer": initial, "sources": source_references(initial, hits)},
        }
        if hallucination_aware:
            v0 = st.run("claim_verification", self.verify, question, initial, hits, "c")
            ha = {"initial_verification": v0.to_dict(), "hallucination_detected": v0.detected,
                  "repair_attempted": False, "repaired_answer": None, "post_repair_verification": None}
            final = initial
            if v0.detected:
                final = st.run("repair", self.repair, question, initial, hits, v0)
                ha.update(repair_attempted=True, repaired_answer=final)
                if self.post_repair_verification:
                    v1 = st.run("post_repair_verification", self.verify, question, final, hits, "r")
                    ha["post_repair_verification"] = v1.to_dict()
            ragas_ha = st.run("ragas_ha", self.ragas_scores, question, final, hits)
            conf = st.run("confidence", confidence_score, hits, final, ragas_ha["F"], ragas_ha["AR"],
                          self.embedder, self.settings.get("confidence", {}))
            ha.update(final_answer=final, final_is_not_found=is_abstention(final),
                      sources=source_references(final, hits), confidence=conf.to_dict(), ragas=ragas_ha)
            record["hallucination_aware"] = ha
        if evaluate_baseline:
            if hallucination_aware and not record["hallucination_aware"]["repair_attempted"]:
                # identical answer and context -> identical scores; reuse instead of recomputing
                rb = dict(record["hallucination_aware"]["ragas"], reused_from_ha=True)
            else:
                rb = st.run("ragas_baseline_eval", self.ragas_scores, question, initial, hits)
            record["baseline"]["ragas"] = rb
        t = st.timings
        base_s = t.get("retrieval", 0) + t.get("generation", 0)
        record["timings"] = t
        record["usage"] = st.usage
        record["latency"] = {
            "baseline_s": round(base_s, 4),
            "hallucination_aware_s": round(base_s + sum(t.get(k, 0) for k in (
                "claim_verification", "repair", "post_repair_verification", "ragas_ha", "confidence")), 4),
        }
        return record

    def answer(self, question: str) -> dict:
        """End-user view (Streamlit): final response, source references, confidence and its indicators."""
        r = self.run(question)
        ha = r["hallucination_aware"]
        return {"query": question, "response": ha["final_answer"], "sources": ha["sources"],
                "confidence": ha["confidence"],
                "repaired": ha["repair_attempted"], "latency_s": r["latency"]["hallucination_aware_s"],
                "retrieved": r["retrieved"]}

    def describe(self) -> dict:
        return {"embeddings": self.embedder.describe(), "llm": self.llm.describe(), "top_k": self.top_k,
                "verifier": getattr(self.verifier, "name", ""), "ragas_backend": self.ragas.name,
                "post_repair_verification": self.post_repair_verification}
