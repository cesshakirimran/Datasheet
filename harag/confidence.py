"""Composite confidence score (Section 4.5).

  RR_raw = (1/k) * sum_i cos(q, d_i)     query embedding vs the k = 5 retrieved chunk embeddings
  SS_raw = (1/k) * sum_i cos(a, d_i)     final answer embedding vs the same chunks
  RR = (RR_raw + 1) / 2,  SS = (SS_raw + 1) / 2      fixed-range min-max normalisation from [-1, 1] to [0, 1]
  F  = RAGAS faithfulness (0..1, no normalisation)
  AR = RAGAS answer relevancy (clipped to [0, 1]; see `relevancy_normalisation`)
  C  = (RR + SS + F + AR) / 4            equal weights of 0.25, no weight optimisation

C is an indicator of estimated reliability, not a calibrated probability. If F or AR could not be computed,
C is left empty (missing) rather than averaged over fewer indicators.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .embeddings import Embedder
from .textutils import strip_citations
from .vectorstore import Hit

INDICATORS = ("RR", "SS", "F", "AR")
INDICATOR_NAMES = {"RR": "Retrieval relevance", "SS": "Semantic similarity", "F": "Faithfulness",
                   "AR": "Answer relevancy"}
GROUPS = (("low", 0.0, 0.33), ("medium", 0.33, 0.66), ("high", 0.66, 1.0))  # 0-0.33, >0.33-0.66, >0.66-1.00


def to_unit(x: float) -> float:
    """Fixed-range min-max normalisation of a cosine similarity: (x + 1) / 2."""
    return (float(x) + 1.0) / 2.0


def composite(values: dict, indicators: tuple[str, ...] = INDICATORS) -> float | None:
    """Equal-weighted arithmetic mean; None if any indicator is missing."""
    vals = [values.get(k) for k in indicators]
    if any(v is None for v in vals):
        return None
    return float(np.mean(vals))


def confidence_group(c: float | None) -> str | None:
    if c is None:
        return None
    for name, lo, hi in GROUPS:
        if (c >= lo if name == "low" else c > lo) and c <= hi:
            return name
    return "high"


@dataclass
class Confidence:
    RR_raw: float
    SS_raw: float
    RR: float
    SS: float
    F: float | None
    AR: float | None
    C: float | None
    group: str | None

    def to_dict(self) -> dict:
        return {k: (None if v is None else (round(v, 4) if isinstance(v, float) else v)) for k, v in asdict(self).items()}


def retrieval_relevance_raw(hits: list[Hit]) -> float:
    return float(np.mean([h.similarity for h in hits])) if hits else 0.0


def semantic_similarity_raw(answer: str, hits: list[Hit], embedder: Embedder, answer_kind: str = "passage") -> float:
    clean = strip_citations(answer)
    if not clean or not hits:
        return 0.0
    a = embedder.embed([clean], answer_kind)[0]
    chunk_vecs = [h.vector for h in hits if h.vector is not None]
    mat = np.vstack(chunk_vecs) if chunk_vecs else embedder.embed([h.chunk.text for h in hits], "passage")
    return float(np.mean(mat @ a))


def score(hits: list[Hit], answer: str, faithfulness: float | None, relevancy: float | None,
          embedder: Embedder, cfg: dict) -> Confidence:
    rr_raw = retrieval_relevance_raw(hits)
    ss_raw = semantic_similarity_raw(answer, hits, embedder, cfg.get("answer_embedding", "passage"))
    ar = relevancy
    if ar is not None:
        if cfg.get("relevancy_normalisation", "clip") == "cosine":
            ar = to_unit(ar)
        else:
            ar = float(min(max(ar, 0.0), 1.0))
    values = {"RR": to_unit(rr_raw), "SS": to_unit(ss_raw), "F": faithfulness, "AR": ar}
    c = composite(values)
    return Confidence(rr_raw, ss_raw, values["RR"], values["SS"], faithfulness, ar, c, confidence_group(c))
