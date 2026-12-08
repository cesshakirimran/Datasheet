"""The RAG system and its four experimental configurations.

  A  Baseline RAG                       retrieve -> rerank -> generate
  B  + Verification & repair            ... -> extract claims -> verify each claim -> repair unsupported claims
  C  + Confidence gate                  ... -> extract claims -> verify -> score R, S, F, AR -> answer / flag / abstain
  D  Hallucination-aware RAG (full)     B and C combined

Hallucination detection = the verifier labels at least one claim of an answer as unsupported or contradicted.
Repair = the generator rewrites the answer using only supported information (or abstains).

All configurations share the same retriever, generator prompt and models, so differences in the
results come only from the hallucination-aware components.

With analysis=True the confidence signals are also computed for configurations that do not use
them (A, B). This "shadow" work is excluded from latency and cost, and lets the evaluation
measure how well the confidence score predicts hallucinations for every configuration.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import prompts
from .confidence import ConfidenceScorer, Signals, answer_relevancy, retrieval_signal, similarity_signal
from .config import Settings
from .embeddings import build_embedder
from .llm import BaseLLM, LLMStats, build_llm
from .reranker import build_reranker
from .textutils import ABSTAIN_MESSAGE, ABSTAIN_TOKEN, is_abstention
from .vectorstore import Hit, VectorStore
from .verifier import ClaimExtractor, Verification, build_verifier

CONFIGS = {
    "A": {"label": "A: Baseline RAG", "repair": False, "gate": False},
    "B": {"label": "B: + Verification & repair", "repair": True, "gate": False},
    "C": {"label": "C: + Confidence gate", "repair": False, "gate": True},
    "D": {"label": "D: Hallucination-aware RAG", "repair": True, "gate": True},
}


@dataclass
class RAGResult:
    question: str
    config: str
    final_answer: str
    decision: str                 # answer | flag | abstain
    model_abstained: bool         # generator (or repair) itself said it cannot answer
    draft_answer: str             # first generated answer
    pre_gate_answer: str          # answer after optional repair, before the confidence gate
    repaired: bool                # the repair step rewrote the answer
    hallucination_detected: bool  # the verifier found >= 1 unsupported/contradicted claim in the draft
    retrieved: list[dict]
    draft_verification: dict      # claims + verdicts of the draft (what detection saw)
    verification: dict            # claims + faithfulness of the pre-gate answer
    signals: dict                 # retrieval, similarity, faithfulness, relevancy, confidence
    timings: dict                 # seconds per stage (counted stages only)
    latency_s: float
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    question_id: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def answered(self) -> bool:
        return self.decision in ("answer", "flag")

    def to_dict(self) -> dict:
        return asdict(self)


class _Meter:
    """Measures a stage: wall time with cached LLM calls replaced by their originally measured latency."""

    def __init__(self, llms: list[BaseLLM]) -> None:
        self.llms = llms
        self.seconds = 0.0
        self.stats = LLMStats()

    def __enter__(self) -> "_Meter":
        self._t0 = time.perf_counter()
        self._before = [l.stats.copy() for l in self.llms]
        return self

    def __exit__(self, *exc) -> None:
        elapsed = time.perf_counter() - self._t0
        for llm, before in zip(self.llms, self._before):
            d = llm.stats.minus(before)
            elapsed += d.seconds - d.wall
            for k in ("calls", "cached_calls", "seconds", "wall", "prompt_tokens", "completion_tokens"):
                setattr(self.stats, k, getattr(self.stats, k) + getattr(d, k))
        self.seconds = max(elapsed, 0.0)


class RAGSystem:
    def __init__(self, settings: Settings, load_index: bool = True) -> None:
        self.settings = settings
        cache = settings.path("cache_path")
        self.embedder = build_embedder(settings["embeddings"])
        self.reranker = build_reranker(settings["reranker"])
        self.llm = build_llm(settings["llm"], cache, settings.get("seed", 42))
        vcfg = settings["verification"]
        self.extractor = ClaimExtractor(self.llm, vcfg.get("claim_extraction", "llm"))
        self.verifier = build_verifier(vcfg, self.llm)
        self.scorer = ConfidenceScorer(settings["confidence"], self._calibration_path())
        # answer relevancy: "llm" = RAGAS method (generated questions), "embedding" = question-answer cosine
        self.relevancy_llm = self.llm if settings["confidence"].get("relevancy", "llm") == "llm" else None
        self.store: VectorStore | None = None
        if load_index:
            self.store = VectorStore.load(settings.path("index_dir"), self.embedder)

    def _calibration_path(self) -> Path | None:
        p = self.settings["confidence"].get("calibration_file")
        if not p:
            return None
        p = Path(p)
        return p if p.is_absolute() else self.settings.root / p

    # ------------------------------------------------------------------ stages

    def retrieve(self, question: str) -> list[Hit]:
        r = self.settings["retrieval"]
        qvec = self.embedder.embed_query(question)
        hits = self.store.search(qvec, int(r.get("top_k", 8)))
        hits = self.reranker.rerank(question, hits)
        return hits[: int(r.get("top_n", 4))]

    def generate(self, question: str, contexts: list[str]) -> str:
        return self.llm.chat(
            [{"role": "system", "content": prompts.GENERATE_SYSTEM},
             {"role": "user", "content": prompts.GENERATE_USER.format(
                 context=prompts.format_context(contexts), question=question)}],
            task="generate", meta={"question": question, "contexts": contexts},
        ).strip()

    def verify(self, question: str, answer: str, contexts: list[str]) -> Verification:
        if is_abstention(answer):
            return Verification([])
        claims = self.extractor.extract(question, answer)
        return self.verifier.verify(claims, contexts)

    def repair(self, question: str, answer: str, contexts: list[str], unsupported: list[str]) -> str:
        return self.llm.chat(
            [{"role": "system", "content": prompts.REPAIR_SYSTEM},
             {"role": "user", "content": prompts.REPAIR_USER.format(
                 context=prompts.format_context(contexts), question=question, answer=answer,
                 unsupported="\n".join(f"- {c}" for c in unsupported))}],
            task="repair", meta={"question": question, "answer": answer, "contexts": contexts,
                                  "unsupported": unsupported},
        ).strip()

    # ------------------------------------------------------------------ full run

    def answer(self, question: str, config: str = "D", analysis: bool = True, question_id: str = "") -> RAGResult:
        if config not in CONFIGS:
            raise ValueError(f"config must be one of {list(CONFIGS)}")
        if self.store is None:
            raise RuntimeError("Index not loaded")
        spec = CONFIGS[config]
        llms = [self.llm]
        timings: dict[str, float] = {}
        counted = LLMStats()

        def run(stage: str, fn, count: bool = True):
            with _Meter(llms) as m:
                out = fn()
            if count:
                timings[stage] = timings.get(stage, 0.0) + m.seconds
                for k in ("calls", "cached_calls", "prompt_tokens", "completion_tokens"):
                    setattr(counted, k, getattr(counted, k) + getattr(m.stats, k))
            return out

        hits = run("retrieval", lambda: self.retrieve(question))
        contexts = [h.chunk.text for h in hits]
        draft = run("generation", lambda: self.generate(question, contexts))
        answer = draft
        repaired = False
        needs_verification = spec["repair"] or spec["gate"]
        verification = Verification([])
        if needs_verification or analysis:
            verification = run("verification", lambda: self.verify(question, answer, contexts), count=needs_verification)
        draft_verification = verification

        if spec["repair"]:
            vcfg = self.settings["verification"]
            rounds = int(vcfg.get("max_repair_rounds", vcfg.get("max_correction_rounds", 1)))
            for _ in range(rounds):
                if is_abstention(answer) or not verification.unsupported:
                    break
                answer = run("repair", lambda: self.repair(question, answer, contexts, verification.unsupported))
                repaired = True
                verification = run("verification", lambda: self.verify(question, answer, contexts))

        model_abstained = is_abstention(answer)

        def score() -> Signals:
            r = retrieval_signal(hits)
            if model_abstained:
                return Signals(r, 0.0, 0.0, 0.0, 0.0)
            s = similarity_signal(answer, hits, self.embedder)
            f = verification.faithfulness
            ar = answer_relevancy(question, answer, self.embedder, self.relevancy_llm)
            return Signals(r, s, f, ar, self.scorer.combine(retrieval=r, similarity=s, faithfulness=f, relevancy=ar))

        signals = run("scoring", score, count=spec["gate"]) if (spec["gate"] or analysis) else Signals(0, 0, 0, 0, 0)

        if model_abstained:
            decision = "abstain"
        elif spec["gate"]:
            decision = self.scorer.decide(signals.confidence)
        else:
            decision = "answer"
        final = ABSTAIN_MESSAGE if decision == "abstain" else answer

        return RAGResult(
            question=question, config=config, final_answer=final, decision=decision,
            model_abstained=model_abstained, draft_answer=draft, pre_gate_answer=answer, repaired=repaired,
            hallucination_detected=bool(draft_verification.unsupported),
            retrieved=[h.to_dict() for h in hits], draft_verification=draft_verification.to_dict(),
            verification=verification.to_dict(), signals=signals.to_dict(),
            timings={k: round(v, 4) for k, v in timings.items()}, latency_s=round(sum(timings.values()), 4),
            llm_calls=counted.calls + counted.cached_calls, prompt_tokens=counted.prompt_tokens,
            completion_tokens=counted.completion_tokens, question_id=question_id,
        )


def ingest(settings: Settings) -> dict:
    """Load documents, chunk, embed and save the index."""
    from .documents import build_chunks

    ch = settings["chunking"]
    chunks = build_chunks(settings.path("corpus_dir"), int(ch.get("chunk_size", 180)), int(ch.get("overlap", 30)))
    embedder = build_embedder(settings["embeddings"])
    store = VectorStore.build(chunks, embedder)
    store.save(settings.path("index_dir"), embedder, {"chunking": dict(ch)})
    docs = sorted({c.doc_id for c in chunks})
    return {"documents": len(docs), "chunks": len(chunks), "index_dir": str(settings.path("index_dir"))}
