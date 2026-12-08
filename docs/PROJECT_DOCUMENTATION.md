# Hallucination-Aware RAG Knowledge Base — Project Documentation

**Thesis:** Design and Evaluation of a Hallucination-Aware Retrieval-Augmented Knowledge Base System for Enterprise
Knowledge Management · MSc, Széchenyi István University · Student: Syeda Khadija Phool · Supervisor: Erdős Ferenc

Version 2.0 follows the Chapter 4 recommended configuration (Web of Science Help Center, E5-base-v2, ChromaDB,
Qwen2.5-7B-Instruct via Ollama, two pipelines, 60 + 10 queries, 30-query annotation).

## 1. Purpose

Enterprise help centres are a natural target for RAG assistants, but a wrong answer delivered fluently costs
trust. The prototype shows how a RAG system can **detect** hallucinated claims (claim-level verification against
the retrieved context), **mitigate** them (one generative repair) and **signal** remaining uncertainty (a
composite confidence score), and how much this changes reliability compared with a plain RAG baseline.

## 2. Mapping to the thesis data sheet

| Data-sheet subtask | Where |
| --- | --- |
| Literature review of RAG and hallucination mitigation | thesis text (RQ framing in `docs/RESEARCH_DESIGN.md`) |
| Design of a hallucination-aware RAG architecture | `docs/architecture.png`, `harag/pipeline.py` |
| Implementation of a prototype knowledge base | `harag/` package, `app.py` |
| Confidence scoring | `harag/confidence.py`, `harag/ragas_metrics.py` |
| Experimental evaluation against a baseline | `harag/evaluation/`, `python -m harag run / analyse` |
| Discussion of results and limitations | generated `results/analysis/report.md`; validity notes in `RESEARCH_DESIGN.md` |

## 3. Architecture

![Architecture](architecture.png)

**Ingestion.** `fetch` downloads all published, non-outdated articles of the help centre through the Zendesk Help
Center API and converts the HTML to structured text (headings, numbered steps, tables kept; images stored as
metadata). `ingest` splits each article into 256-token windows with 50 tokens of overlap (counted with the E5
tokenizer), embeds each chunk as `passage: <text>` with E5-base-v2 on CPU, and stores vectors, text and metadata
(article title, URL, section, chunk index) in a persistent ChromaDB collection with an HNSW cosine index.

**Query time.** The query is embedded as `query: <text>`; the 5 nearest chunks are retrieved. Qwen2.5 answers
from these numbered passages with citations. This initial answer is the baseline output. The hallucination-aware
pipeline continues with the same answer: claim extraction → claim verification (one JSON call, label per claim)
→ if anything is unsupported or contradicted, one repair → one post-repair verification → RAGAS faithfulness and
answer relevancy of the final answer → C = (RR + SS + F + AR) / 4.

**Output.** The Streamlit app shows the final answer, the source articles (cited passages, or all retrieved
articles if none are cited), C with a low / medium / high label, and optionally the four indicators.

## 4. Components

| Module | Responsibility | Notes |
| --- | --- | --- |
| `sources/zendesk.py` | API client and HTML conversion | pagination via `next_page`, retries on 429/5xx, delay between calls |
| `documents.py` | documents and chunking | E5 tokenizer offsets keep chunk text exact; regex tokenizer offline |
| `embeddings.py` | E5 embeddings | normalised vectors; `kind="query"/"passage"` selects the prefix |
| `vectorstore.py` | ChromaDB / NumPy stores | index metadata checked against the config on load |
| `llm.py` | Ollama client | `num_ctx`, `num_predict` per task, `seed`, `format: json`; SQLite response cache; token and latency accounting; context-overflow warnings |
| `prompts.py` | prompts | generation, claim extraction, verification, repair, RAGAS (built-in) |
| `verifier.py` | claims and verdicts | conservative handling of missing verdicts |
| `ragas_metrics.py` | F and AR | `library` (official RAGAS, langchain-ollama) or `builtin` |
| `confidence.py` | C | (x+1)/2 normalisation, equal weights, groups 0–0.33 / >0.33–0.66 / >0.66–1 |
| `pipeline.py` | both pipelines | one record per query with stage timings and LLM usage |
| `queries.py` | query set | Excel template with dropdowns, loader (xlsx/csv), validator |
| `evaluation/experiment.py` | pilot and main runs | resumable, fingerprinted, hardware info, pilot feasibility report |
| `evaluation/annotation.py` | blind workbook | stratified sample, opaque IDs, separate key, import with completeness checks |
| `evaluation/analysis.py` | RQ1–RQ3, cost/latency | Markdown report, `results.json`, CSV tables, figures |

## 5. Data produced

| Path | Content |
| --- | --- |
| `data/wos/articles.jsonl`, `articles_manifest.csv`, `fetch_meta.json` | downloaded articles (git-ignored) |
| `data/index/` | ChromaDB, `chunks.jsonl`, `meta.json`, `corpus_stats.json` |
| `data/queries/queries.xlsx` | your 10 pilot + 60 main queries |
| `results/pilot/` | `records.jsonl`, `run_meta.json`, `pilot_report.md` |
| `results/main/` | `records.jsonl` (both pipelines per query), `run_meta.json` |
| `results/annotation/` | `annotation_workbook.xlsx`, `annotation_key.json` (do not open while annotating), `labels.json` |
| `results/analysis/` | `report.md`, `results.json`, `records_summary.csv`, `human_responses.csv`, `rq3_rows.csv`, figures |

Each record holds: the query, the 5 retrieved chunks with similarities, the initial answer, claims and verdicts,
repair and post-repair verification, final answer, sources, RR/SS/F/AR/C, RAGAS details, stage timings and LLM
token usage.

## 6. Pilot study

`python -m harag pilot` runs the 10 pilot queries and writes a feasibility report: JSON parse failures, answers
that hit the 400-token limit, prompts at risk of exceeding the 4,096-token context, RAGAS failures, repair and
post-repair outcomes, and latency with an estimate for the main run. Decisions taken after the pilot (for example
switching the RAGAS back-end or dropping post-repair verification) are made in `config.yaml` and reported in the
thesis. Pilot queries are never used in the main evaluation.

## 7. Installation

See the README quick start. Requirements: Python 3.10–3.12, Ollama, ~5 GB disk for the model, ~0.5 GB for E5.
On the thesis laptop (i9-13900H, 16 GB RAM, RTX 4060 8 GB) Ollama runs the Q4_K_M model on the GPU and E5 on the
CPU.

## 8. Testing

`python -m pytest -q` (also on GitHub Actions for Python 3.10 and 3.12) covers chunk sizes and overlap, HTML
conversion, Zendesk pagination (mock session), the Ollama request options, caching and context warnings (mock
server), verdict parsing, the confidence formula and groups, query validation, stratified sampling, the RQ1–RQ3
formulas on hand-computed examples, and an offline end-to-end run (ingest → pilot → run → annotation →
analysis). ChromaDB, E5 and the RAGAS library are exercised on the real machine, not in CI.

## 9. Limitations

- One annotator, no inter-annotator agreement; claim lists come from the system's own extraction.
- The same LLM generates, judges, repairs and computes RAGAS (self-evaluation bias).
- 30 annotated queries: wide confidence intervals; results are indicative, not generalisable.
- One knowledge base, one model family, one chunking strategy; English only.
- C is an indicator, not a calibrated probability; equal weights are not optimised.
