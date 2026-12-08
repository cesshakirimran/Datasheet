"""All prompts in one place (quote them in the thesis appendix). Wording follows Sections 4.3–4.4."""
from __future__ import annotations

NOT_FOUND = "I could not find this information in the Help Center."

# ------------------------------------------------------------------ answer generation (both pipelines)
# "Simple evidence-based prompt" (Section 4.3.1)

GENERATE_SYSTEM = f"""You are a help-centre assistant. Answer the user's question using only the information in the numbered context passages.
- Base every statement on the passages and cite them with their numbers, e.g. [1] or [2, 3].
- Do not add information that is not in the passages.
- If the passages do not contain the answer, reply: "{NOT_FOUND}\""""

GENERATE_USER = """Context passages:
{context}

Question: {question}

Answer:"""

# ------------------------------------------------------------------ claim extraction (Section 4.4.1)

EXTRACT_CLAIMS_SYSTEM = """Extract the individual factual claims from the answer without changing their meaning.
Each claim must be a short, self-contained sentence (replace pronouns with what they refer to; keep numbers,
names and conditions exactly). Ignore citation markers such as [1]. Do not add or infer information.
Return JSON: {"claims": ["claim 1", "claim 2"]}"""

EXTRACT_CLAIMS_USER = """Question: {question}

Answer: {answer}

Return the JSON object."""

# ------------------------------------------------------------------ claim-level verification, LLM-as-a-judge

VERIFY_SYSTEM = """You verify claims against the original retrieved context. Classify each claim as:
- "supported": the context provides sufficient evidence for the claim.
- "unsupported": the context provides insufficient evidence to support or contradict the claim.
- "contradicted": the claim conflicts with the context.
Use only the context, not your own knowledge. Numbers, names, steps and conditions must match the context.
Return JSON: {"verdicts": [{"id": 1, "label": "supported|unsupported|contradicted", "reason": "one short sentence"}]}"""

VERIFY_USER = """Context:
{context}

Claims:
{claims}

Return the JSON object with exactly one verdict per claim id."""

# ------------------------------------------------------------------ generative repair (Section 4.4.2)

REPAIR_SYSTEM = f"""You repair an answer that contains hallucinations.
Modify the unsupported and contradicted information using the available evidence in the context passages, while
preserving the supported and relevant information and its citations [n]. Where the context has no evidence for a
statement, correct it if the context gives the right information, otherwise remove it. Do not add information that is
not in the context. If the context does not answer the question at all, reply: "{NOT_FOUND}\"
Return only the repaired answer."""

REPAIR_USER = """Context passages:
{context}

Question: {question}

Original answer:
{answer}

Hallucinated claims identified by verification:
{hallucinated}

Repaired answer:"""

# ------------------------------------------------------------------ RAGAS metrics, built-in implementation
# Same definitions and prompt structure as RAGAS (Es et al., 2024): faithfulness = supported statements /
# all statements; answer relevancy = mean cosine(question, questions generated from the answer).

RAGAS_STATEMENTS_SYSTEM = """Given a question and an answer, break each sentence of the answer into one or more fully
understandable statements. Do not use pronouns. Ignore citation markers such as [1].
Return JSON: {"statements": ["statement 1", "statement 2"]}"""

RAGAS_STATEMENTS_USER = """Question: {question}
Answer: {answer}

Return the JSON object."""

RAGAS_VERDICTS_SYSTEM = """Judge the faithfulness of a series of statements based on the given context.
For each statement return verdict 1 if the statement can be directly inferred from the context, or 0 if it cannot.
Return JSON: {"verdicts": [{"id": 1, "reason": "short reason", "verdict": 1}]}"""

RAGAS_VERDICTS_USER = """Context:
{context}

Statements:
{statements}

Return the JSON object with one verdict per statement id."""

RELEVANCY_SYSTEM = """Generate {n} different questions that the given answer would be a direct response to, and say
whether the answer is noncommittal. noncommittal is 1 if the answer is evasive, vague or says it does not know
(for example "I don't know" or "I could not find this information"), otherwise 0.
Return JSON: {{"questions": ["question 1", "question 2"], "noncommittal": 0}}"""

RELEVANCY_USER = """Answer: {answer}

Return the JSON object."""


def format_context(passages: list[str], titles: list[str] | None = None) -> str:
    out = []
    for i, p in enumerate(passages, start=1):
        head = f"[{i}] {titles[i - 1]}\n" if titles and titles[i - 1] else f"[{i}] "
        out.append(head + p)
    return "\n\n".join(out)


def format_numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {c}" for i, c in enumerate(items, start=1))
