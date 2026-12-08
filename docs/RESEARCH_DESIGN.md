# Research design: methodology → code → command

This file maps each part of the Chapter 4 methodology ("recommended configuration") to the code that implements it,
so the thesis text, the repository and the results stay consistent. Section numbers follow the configuration
document.

## Main research question

How can a hallucination-aware RAG system detect, mitigate and signal hallucinations in answers drawn from an
enterprise knowledge base, compared with a baseline RAG system?

Answered by comparing two pipelines that share retrieval and the initial answer (`harag/pipeline.py`), on 60 main
queries, with 30 of them annotated by hand.

## 4.2 Knowledge base

| Decision | Implementation |
| --- | --- |
| Web of Science Help Center (Zendesk) | `harag/sources/zendesk.py`: Help Center API (`/api/v2/help_center/{locale}/articles.json`, paged, 429/5xx retry, polite delay). `python -m harag fetch` |
| Requests + BeautifulSoup | `requests` session; `html_to_text` keeps headings, lists, tables and code as text |
| Title + URL metadata | every article and chunk carries `title`, `url` (Zendesk `html_url`), category, section, `updated_at` |
| Images as metadata only | image `src`/`alt` stored in `images`, removed from the text; never embedded |
| Drafts / outdated articles | skipped by default and counted in `fetch_meta.json` |

Record in the thesis: download date, number of articles and chunks (`data/wos/fetch_meta.json`,
`data/index/corpus_stats.json`).

## 4.3 System configuration

| Decision | Setting (`config.yaml`) | Code |
| --- | --- | --- |
| Fixed-length chunks, 256 tokens, 50 overlap | `chunking` | `documents.fixed_token_chunks`, tokens counted with the E5 tokenizer |
| E5-base-v2, 768-d, CPU, `query:`/`passage:` prefixes | `embeddings` | `embeddings.SentenceTransformerEmbedder` |
| ChromaDB, HNSW defaults, cosine distance | `vector_store` | `vectorstore.ChromaStore` (similarity = 1 − distance) |
| Dense retrieval, top-k = 5, no reranking | `retrieval.top_k: 5` | `HallucinationAwareRAG.retrieve` |
| Qwen2.5-7B-Instruct Q4_K_M via Ollama | `llm` | `llm.OllamaLLM` (native `/api/chat`) |
| Temperature 0, fixed seed, num_ctx 4096, 400 answer tokens, sequential | `llm.temperature/seed/num_ctx/max_tokens` | options sent on every call; queries run one after another |
| Same LLM for generation, extraction, verification, repair, RAGAS | one `llm` block | one client object shared by all steps |
| Simple evidence-based prompt | – | `prompts.GENERATE_*` |
| Streamlit UI for end users only | – | `app.py` (answer, sources, confidence, optional indicators) |

The Ollama client warns when a prompt plus its output limit may exceed `num_ctx` (Ollama truncates silently);
the pilot report lists these warnings per LLM task.

## 4.4 Hallucination detection and mitigation

1. **Claim extraction** – `ClaimExtractor` (LLM, JSON `{"claims": [...]}`), claim IDs `c1, c2, …`.
2. **Verification** – `LLMVerifier`: all claims of a response in one call, labels supported / unsupported /
   contradicted against the retrieved context only. A missing or unparseable verdict counts as *unsupported* and
   the record is marked `parse_failed` (reported in the pilot).
3. **Generative repair** – one attempt, only if ≥ 1 claim is unsupported or contradicted (`prompts.REPAIR_*`):
   fix with context evidence or remove; keep supported content.
4. **Post-repair verification** – one pass on the repaired answer (`verification.post_repair_verification`),
   recorded but not followed by another repair. The pilot report shows how often it still finds problems, which
   supports the decision to keep or drop it.

## 4.5 Composite confidence

`harag/confidence.py`:

- RR_raw = mean cos(q, d_i) over the 5 retrieved chunks (E5 vectors from ChromaDB)
- SS_raw = mean cos(a, d_i), a = final answer embedding (`passage:` prefix, citations removed)
- RR = (RR_raw + 1) / 2, SS = (SS_raw + 1) / 2
- F = RAGAS faithfulness, AR = RAGAS answer relevancy (`harag/ragas_metrics.py`, E5 embeddings)
- C = (RR + SS + F + AR) / 4; missing F or AR → C missing (reported, never averaged over fewer indicators)

RAGAS back-end: `library` (official package, Qwen2.5 via langchain-ollama) is the default. If the pilot shows that
the library fails with the local model, switch to `builtin`, which implements the same definitions with the same
model, and report the switch.

## 4.6 Queries and annotation

| Decision | Implementation |
| --- | --- |
| 60 main + 10 separate pilot queries; factual / procedural / multi-document | `queries-template` (Excel with dropdowns), `queries-validate` (counts, types, duplicates, URLs, information points) |
| Reference answers, source URLs, required information points from official docs | columns of the template; written by the researcher |
| 30 queries, stratified random by type | `annotation.stratified_sample` (proportional allocation, seed 42) |
| 60 response records (30 baseline + 30 HA), blind | `annotation-export`: shuffled opaque IDs R01–R60, no pipeline names, labels or scores; key in a separate file |
| Claim-level labels vs retrieved context, unique claim IDs | sheet *Claims* (`R07-C2`, …) + sheet *Contexts* |
| Answer-level binary correctness; coverage per information point | sheets *Responses* and *Coverage* |
| Single annotator, Microsoft Excel | dropdown validation; `annotation-import` checks completeness |

Note for the thesis: the claim lists are the system's extracted claims. Missed statements can be noted in the
`missing_claims` column; report this as a limitation of RQ1 (claim extraction errors are outside the comparison).

## 4.7 Analysis

All in `harag/evaluation/analysis.py`, run by `python -m harag analyse`.

**RQ1** – claims of the initial responses of the 30 sampled queries (= baseline response records):
precision, recall, F1 with positive class *hallucinated*; 2×2 confusion; 3-class table. Supplementary: 3-class
agreement and the consistency of claims labelled twice (unrepaired responses appear in both pipelines).

**RQ2** – RAGAS F and AR means for both pipelines (all 60 main queries and the 30 annotated); the HA scores are
the ones used for C. HR = N_h / N × 100 (human: ≥ 1 unsupported or contradicted claim), HR reduction =
HR_B − HR_H in percentage points, AC = K_c / K_t × 100 (pooled information points). Also by query type.

**RQ3** – AUROC of C against human correctness for the 30 HA final responses; reliability groups 0–0.33,
>0.33–0.66, >0.66–1.00 with n, mean C and accuracy; leave-one-component-out ΔAUROC_i = AUROC_full − AUROC_(−i)
with C_(−i) the equal-weight mean of the other three indicators (4 + 1 configurations). Bootstrap CI for AUROC and
single-indicator AUROCs are reported as supplementary.

**Secondary** – latency per pipeline and per stage, LLM calls and tokens per query, API cost 0, hardware
(`run_meta.json`: OS, CPU, RAM, GPU, package versions). Baseline RAGAS scoring is evaluation work and not counted
in baseline latency.

## Validity notes

- **Self-evaluation bias**: the same model generates, verifies, repairs and evaluates (RAGAS). RQ1 and the human
  measures of RQ2/RQ3 do not depend on it; discuss it for the RAGAS results.
- **Shared initial answer**: differences between the pipelines come only from verification and repair.
- **Small annotated sample** (30 queries): report counts with every percentage; AUROC CI is wide.
- **Reproducibility**: temperature 0, fixed seed, response cache, fingerprinted runs (a changed setting starts a
  new run instead of mixing records).
- **Out of scope**: other KBs, embeddings, vector DBs, LLMs, repair strategies; fine-tuning; sparse/hybrid
  retrieval; reranking; abstention gate; weight optimisation; multimodal, agentic or graph RAG; business impact.
