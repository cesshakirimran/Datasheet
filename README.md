# Hallucination-Aware RAG Knowledge Base (MSc thesis prototype)

[![Tests](https://github.com/cesshakirimran/Datasheet/actions/workflows/tests.yml/badge.svg)](https://github.com/cesshakirimran/Datasheet/actions/workflows/tests.yml)

Software for the thesis *Design and Evaluation of a Hallucination-Aware Retrieval-Augmented Knowledge Base System
for Enterprise Knowledge Management*. It implements the configuration of Chapter 4: a question-answering system
over the **Web of Science Help Center** that checks each claim of an answer against the retrieved articles,
repairs hallucinated claims once, and reports a composite confidence score. It also contains everything
needed to run the experiment and answer RQ1–RQ3: pilot, main run, a blind Excel annotation workbook and the
analysis.

Everything runs locally and free of API cost: **Qwen2.5-7B-Instruct (Q4_K_M) through Ollama**,
**E5-base-v2** embeddings on CPU and **ChromaDB**.

**Start here:** [What to do next – step-by-step guide](docs/NEXT_STEPS.md) ·
[research design: methodology → code → command](docs/RESEARCH_DESIGN.md) ·
[project documentation](docs/PROJECT_DOCUMENTATION.md)

## Project status

| Part | Status |
| --- | --- |
| Knowledge base download, chunking, E5 embeddings, ChromaDB index | done |
| Baseline and hallucination-aware pipelines, confidence score | done |
| Streamlit end-user interface | done |
| Pilot report, main run, blind annotation workbook, RQ1–RQ3 analysis | done |
| Tests (offline, mock servers) and CI | done, passing |
| Run with the real models on the thesis laptop | **to do** ([guide](docs/NEXT_STEPS.md), steps 1–3) |
| Write the 10 pilot + 60 main queries | **to do** (step 4) |
| Pilot and its decisions, main run | **to do** (steps 5–6) |
| Annotate 60 responses, analysis, write-up | **to do** (steps 7–9) |

![Architecture](docs/architecture.png)

## The two pipelines

| | Baseline RAG | Hallucination-aware RAG |
| --- | --- | --- |
| Retrieval | E5-base-v2 + ChromaDB (HNSW, cosine), top 5 chunks | same retrieved chunks |
| Answer | Qwen2.5, evidence-based prompt, temperature 0 | same initial answer |
| Verification | – | LLM extracts claims; LLM-as-a-judge labels each claim supported / unsupported / contradicted against the retrieved context (JSON) |
| Repair | – | one generative repair if any claim is unsupported or contradicted, then one post-repair verification pass |
| Output | answer + sources | final answer + source articles + confidence C = (RR + SS + F + AR) / 4 |

No abstention gate and no weight optimisation: C is shown to the user as an indicator of reliability.

## Research questions

| | Measures | Data | Command |
| --- | --- | --- | --- |
| **RQ1** verification accuracy | precision, recall, F1 (hallucinated = unsupported ∪ contradicted), 2×2 and 3-class confusion | system claim labels vs human claim labels, initial responses of the 30 annotated queries | `analyse` |
| **RQ2** baseline vs hallucination-aware | RAGAS faithfulness and answer relevancy; hallucination rate HR, HR reduction (pp), answer coverage AC | RAGAS on all 60 main queries; HR and AC from 60 human-annotated response records | `analyse` |
| **RQ3** confidence vs correctness | AUROC, reliability table (0–0.33 / >0.33–0.66 / >0.66–1), leave-one-component-out ΔAUROC | C of the 30 annotated hallucination-aware responses vs human binary correctness | `analyse` |
| secondary | latency per stage, LLM calls, tokens; API cost 0 | all main queries | `analyse` |

## Quick start (Windows 11, the thesis laptop)

1. Install [Python 3.11](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download), then in PowerShell:

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
git clone https://github.com/cesshakirimran/Datasheet.git
cd Datasheet
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Build the knowledge base and check the setup:

```powershell
python -m harag fetch        # Web of Science Help Center articles -> data/wos/articles.jsonl
python -m harag ingest       # 256-token chunks, E5-base-v2, ChromaDB -> data/index/
python -m harag check
python -m harag ask "How do I export records to EndNote?"
streamlit run app.py         # end-user interface
```

3. Prepare the queries (by hand, from the official articles):

```powershell
python -m harag queries-template   # data/queries/queries.xlsx: 10 pilot + 60 main rows
python -m harag queries-validate
```

4. Run the experiment and annotate:

```powershell
python -m harag pilot              # 10 pilot queries -> results/pilot/pilot_report.md (feasibility checks)
python -m harag run                # 60 main queries, both pipelines -> results/main/records.jsonl
python -m harag annotation-export  # results/annotation/annotation_workbook.xlsx (blind, 60 response records)
#   ... annotate the workbook in Excel ...
python -m harag annotation-import results/annotation/annotation_workbook.xlsx
python -m harag analyse            # results/analysis/report.md + figures + results.json
```

The full checklist with explanations, time estimates and troubleshooting is in
[docs/NEXT_STEPS.md](docs/NEXT_STEPS.md). `scripts/run_experiment.ps1` runs steps 2–4 in order (macOS/Linux: `scripts/run_experiment.sh`). Runs resume
after an interruption, and every LLM response is cached, so a rerun with the same settings gives the same output.

## Try it without models

The offline profile uses a CC BY 4.0 example corpus (53 GitHub Docs articles), an example query set in the
thesis format, a deterministic "demo" LLM that injects errors on purpose, and synthetic labels. It tests every
step in a few seconds. **Its numbers are not results.**

```bash
pip install -r requirements-core.txt
bash scripts/run_offline_demo.sh     # or run the commands inside it with --config config.offline.yaml
python -m pytest -q
```

## Repository layout

```
harag/
  sources/zendesk.py      Zendesk Help Center API client, HTML -> text (images kept as metadata)
  documents.py            documents, fixed-length token chunking (E5 tokenizer)
  embeddings.py           E5 with query:/passage: prefixes (+ TF-IDF offline stand-in)
  vectorstore.py          ChromaDB HNSW cosine store (+ NumPy offline store)
  llm.py                  Ollama client (num_ctx, num_predict, seed, JSON mode, cache, token accounting)
  prompts.py              all prompts (for the thesis appendix)
  verifier.py             claim extraction + LLM-as-a-judge verification
  ragas_metrics.py        RAGAS faithfulness + answer relevancy (official library or built-in)
  confidence.py           RR, SS normalisation and composite confidence C
  pipeline.py             baseline and hallucination-aware pipelines
  queries.py              query template, loader, validator
  evaluation/             experiment.py (pilot/main runs), annotation.py (Excel), analysis.py (RQ1-RQ3)
  cli.py                  command-line interface
app.py                    Streamlit end-user interface
config.yaml               thesis configuration;  config.offline.yaml: offline example
examples/github_docs/     example corpus + example queries (offline profile and tests)
docs/                     next steps, research design, project documentation, architecture diagram
scripts/                  experiment scripts (PowerShell, bash), offline demo
tests/                    unit + end-to-end tests (mock Ollama and Zendesk servers)
```

## Data and licensing notes

- Web of Science Help Center content belongs to Clarivate. It is downloaded to `data/wos/` on your machine and is
  **git-ignored**; do not commit it. Cite the help centre and the download date (`data/wos/fetch_meta.json`).
- The example corpus in `examples/github_docs/` is from [github/docs](https://github.com/github/docs), CC BY 4.0.
- Qwen2.5 is Apache 2.0; E5-base-v2 is MIT; ChromaDB and RAGAS are Apache 2.0.
