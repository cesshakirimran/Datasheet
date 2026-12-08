"""Claim-level context-grounded verification (Section 4.4.1).

1. ClaimExtractor: the LLM extracts individual factual claims from a response (JSON).
2. LLMVerifier (LLM-as-a-judge): each claim is classified against the original retrieved context as
   supported / unsupported / contradicted (structured JSON).
Unsupported and contradicted claims are context-related faithfulness hallucinations.

LexicalVerifier is a word/number-overlap stand-in used only by the offline profile and tests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import prompts
from .llm import BaseLLM
from .textutils import content_tokens, is_abstention, numbers_in, split_sentences, strip_citations

LABELS = ("supported", "unsupported", "contradicted")


@dataclass
class ClaimVerdict:
    claim_id: str
    claim: str
    label: str          # supported | unsupported | contradicted
    reason: str = ""

    @property
    def hallucinated(self) -> bool:
        return self.label != "supported"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verification:
    claims: list[ClaimVerdict]
    parse_failed: bool = False

    @property
    def hallucinated(self) -> list[ClaimVerdict]:
        return [c for c in self.claims if c.hallucinated]

    @property
    def detected(self) -> bool:
        return bool(self.hallucinated)

    def to_dict(self) -> dict:
        return {"detected": self.detected, "n_claims": len(self.claims), "n_hallucinated": len(self.hallucinated),
                "parse_failed": self.parse_failed, "claims": [c.to_dict() for c in self.claims]}


class ClaimExtractor:
    def __init__(self, llm: BaseLLM | None, method: str = "llm") -> None:
        self.llm, self.method = llm, method

    def extract(self, question: str, answer: str) -> list[str]:
        clean = strip_citations(answer)
        if not clean or is_abstention(answer):
            return []
        if self.method == "llm" and self.llm is not None:
            data = self.llm.chat_json(
                [{"role": "system", "content": prompts.EXTRACT_CLAIMS_SYSTEM},
                 {"role": "user", "content": prompts.EXTRACT_CLAIMS_USER.format(question=question, answer=clean)}],
                task="extract_claims", meta={"question": question, "answer": answer})
            claims = [str(c).strip() for c in data.get("claims", []) if str(c).strip()]
            if claims:
                return claims
        return split_sentences(clean)  # "sentences" method, or fallback when the JSON could not be parsed


def lexical_support(claim: str, contexts: list[str]) -> float:
    claim = strip_citations(claim)
    toks = set(content_tokens(claim))
    if not toks:
        return 1.0
    nums, best = numbers_in(claim), 0.0
    for ctx in contexts:
        sents = split_sentences(ctx)
        for i in range(len(sents)):
            window = " ".join(sents[i:i + 2])
            if nums and not nums <= numbers_in(window):
                continue
            best = max(best, len(toks & set(content_tokens(window))) / len(toks))
    return best


class LLMVerifier:
    name = "llm-judge"

    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm

    def verify(self, claims: list[str], contexts: list[str], titles: list[str] | None = None,
               id_prefix: str = "c") -> Verification:
        if not claims:
            return Verification([])
        data = self.llm.chat_json(
            [{"role": "system", "content": prompts.VERIFY_SYSTEM},
             {"role": "user", "content": prompts.VERIFY_USER.format(
                 context=prompts.format_context(contexts, titles), claims=prompts.format_numbered(claims))}],
            task="verify_claims", meta={"claims": claims, "contexts": contexts})
        by_id = {}
        for v in data.get("verdicts", []) if isinstance(data.get("verdicts"), list) else []:
            try:
                by_id[int(v.get("id"))] = v
            except (TypeError, ValueError, AttributeError):
                continue
        out = []
        for i, claim in enumerate(claims, start=1):
            v = by_id.get(i, {})
            label = str(v.get("label", "")).lower().strip()
            if label not in LABELS:
                label = "unsupported"  # missing or unparseable verdict: treated conservatively, and counted
            out.append(ClaimVerdict(f"{id_prefix}{i}", claim, label, str(v.get("reason", ""))))
        return Verification(out, parse_failed=len(by_id) < len(claims))


class LexicalVerifier:
    name = "lexical"

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def verify(self, claims: list[str], contexts: list[str], titles=None, id_prefix: str = "c") -> Verification:
        out = []
        for i, c in enumerate(claims, start=1):
            s = lexical_support(c, contexts)
            label = "supported" if s >= self.threshold else ("contradicted" if numbers_in(c) and s == 0 else "unsupported")
            out.append(ClaimVerdict(f"{id_prefix}{i}", c, label, f"overlap {s:.2f}"))
        return Verification(out)


def build_verifier(cfg: dict, llm: BaseLLM | None):
    method = cfg.get("method", "llm")
    if method == "llm":
        return LLMVerifier(llm)
    if method == "lexical":
        return LexicalVerifier()
    raise ValueError(f"Unknown verification method: {method} (use llm, or lexical for offline tests)")
