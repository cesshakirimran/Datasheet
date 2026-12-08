# Hallucination-Aware RAG Knowledge Base (prototype)

[![Tests](https://github.com/cesshakirimran/Datasheet/actions/workflows/tests.yml/badge.svg)](https://github.com/cesshakirimran/Datasheet/actions/workflows/tests.yml)

A retrieval-augmented question-answering system over an enterprise help-centre corpus (the official
[GitHub Docs](https://docs.github.com)). It checks every claim of its answers against the retrieved
documentation, repairs unsupported claims, scores its confidence and abstains instead of guessing. The
repository also contains the complete evaluation for the three research questions, including blind
human-labelling workflows.

Everything runs locally with open models (Ollama + Hugging Face), or with any OpenAI-compatible API.

Documentation: [research design (RQ → method → command)](docs/RESEARCH_DESIGN.md) ·
[project documentation](docs/PROJECT_DOCUMENTATION.md)

```
question ─► retrieve (dense vectors) ─► rerank (cross-encoder) ─► generate answer with [n] citations     ← A: baseline
                                                                        │
           DETECT   split the answer into atomic claims ─► verify each claim against the passages (NLI / LLM judge)
                                                                        │
           REPAIR   rewrite the answer without the unsupported claims (or abstain)                        ← B
                                                                        │
           SCORE    C = f(R retrieval relevance, S semantic similarity, F faithfulness, AR answer relevancy)
           GATE     C ≥ τ → answer   ·   C < τ → abstain                                                  ← C (gate only), D (all)
```

## Research questions and where they are answered

| | Question | Measured by | Command | Output |
| --- | --- | --- | --- | --- |
| **Main** | How do detection, verification, repair and confidence scoring affect the reliability of QA over an enterprise help-centre corpus compared with baseline RAG? | RQ1 + RQ2 + RQ3 together | all below | all below |
| **RQ1** | How accurately does claim-level verification identify unsupported or contradicted claims, compared with human labels? | Precision, recall, F1, κ, MCC, 3-class confusion matrix, answer-level detection, AUROC of the NLI score; inter-annotator κ | `rq1-export` → label → `rq1-eval` | `results/rq1/rq1_report.md` |
| **RQ2** | How does hallucination-aware RAG compare with baseline RAG on faithfulness, answer relevance, hallucination rate and answer coverage? | Configs A–D on the same test questions; McNemar, bootstrap CI, Wilcoxon | `calibrate` → `evaluate` | `results/test/report.md` |
| **RQ3** | How well does the composite confidence score (R, S, RAGAS faithfulness F, RAGAS answer relevancy AR) predict human-judged correctness, and which components contribute most? | AUROC with CIs per component and composite, logistic coefficients, cross-validated drop-one ablation, calibration, accuracy–coverage | `rq3-export` → label → `rq3-eval` | `results/rq3/rq3_report.md` |

Human claim labels (RQ1) and human correctness labels against official reference answers (RQ3) are the
independent references; the LLM judge used for RQ2 is validated against both.

## What is in the project

| Component | Files | What it does |
| --- | --- | --- |
| Help-centre corpus | `tools/build_github_docs_corpus.py`, `data/corpus/`, `data/corpus_sources.csv` | 53 official GitHub Docs articles (2FA, passkeys, account security, tokens, SSH, commit signing, billing, account), built reproducibly from the github/docs repository |
| Evaluation questions | `data/eval/make_questions.py`, `data/eval/questions.jsonl` | 137 questions: 102 answerable + 10 multi-passage with reference answers and verbatim evidence quotes, 25 unanswerable near misses |
| Ingestion and retrieval | `harag/documents.py`, `embeddings.py`, `vectorstore.py`, `reranker.py` | Section-aware chunking, bge embeddings, exact cosine search, bge cross-encoder reranker |
| Generation | `harag/pipeline.py`, `prompts.py`, `llm.py` | Grounded answers with [n] citations; any OpenAI-compatible LLM; SQLite response cache with cost tracking |
| Detection and verification | `harag/verifier.py` | Atomic claim extraction; verification by NLI (DeBERTa-v3), LLM-as-a-judge, or lexical overlap |
| Repair | `harag/pipeline.py` | Rewrites answers so unsupported claims are removed, or abstains |
| Confidence scoring | `harag/confidence.py`, `evaluation/calibration.py` | R, S, F, AR combined (weighted or logistic), fitted on the calibration split |
| RQ2 evaluation | `evaluation/runner.py`, `judge.py`, `metrics.py`, `report.py` | Configs A–D, LLM judge, metrics, statistical tests, figures, report |
| RQ1 study | `evaluation/claims_study.py` | Blind claim export; every verifier scored against human claim labels |
| RQ3 study | `evaluation/correctness_study.py` | Blind answer export; confidence components vs human correctness |
| RAGAS cross-check | `evaluation/ragas_eval.py` | Optional official RAGAS library scores (also used as extra predictors in RQ3) |
| Demo and annotation UI | `app.py` | Ask (baseline vs hallucination-aware side by side), results, **Annotate** (label claims and answers), knowledge base upload |

## The four configurations

| | Retrieval + rerank + generation | Detection + repair | Confidence gate (abstain) |
| --- | --- | --- | --- |
| **A** Baseline RAG | ✓ | | |
| **B** + Verification & repair | ✓ | ✓ | |
| **C** + Confidence gate | ✓ | (verification used only for the score) | ✓ |
| **D** Hallucination-aware RAG | ✓ | ✓ | ✓ |

All four share the same retriever, prompt, models and questions, so differences come only from the added
components. B and C are ablations that show what each component contributes.

## The help-centre corpus

The corpus is the official GitHub help centre, **GitHub Docs**, licensed under
[CC BY 4.0](https://github.com/github/docs/blob/main/LICENSE). `tools/build_github_docs_corpus.py` takes the
Markdown source from the [github/docs](https://github.com/github/docs) repository, resolves its Liquid
templating for GitHub.com (Free/Pro/Team) and writes clean articles; `data/corpus_sources.csv` records each
article's official URL and the source commit. To rebuild or update it:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/github/docs.git ghdocs
git -C ghdocs sparse-checkout set content/authentication content/billing content/account-and-profile \
    data/variables data/reusables data/features
python tools/build_github_docs_corpus.py ghdocs
python data/eval/make_questions.py      # re-checks every evidence quote against the new articles
```

Every answerable question carries verbatim quotes from the official article it is answered by;
`make_questions.py` refuses to write the question set if any quote is missing from the corpus.

---

## 1. Quick check without any models (2 minutes)

The offline profile uses a deterministic fake LLM that deliberately injects errors, TF-IDF retrieval and a
lexical verifier. It only proves the code runs end to end. **Its numbers are not research results.**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # or: conda env create -f environment.yml && conda activate harag

bash scripts/run_offline_demo.sh   # ingest -> ask -> calibrate -> evaluate -> rq1/rq3 exports
python -m pytest -q
```

On Windows without bash, run the commands listed in `scripts/run_offline_demo.sh` one by one.

## 2. Real setup

### 2.1 Models

Install [Ollama](https://ollama.com) and pull a generator and a judge model. The judge should differ from
the generator and ideally be stronger:

```bash
ollama pull llama3.1:8b     # generator (~5 GB, runs on 16 GB RAM laptops)
ollama pull qwen2.5:14b     # judge (~9 GB); on weaker machines use qwen2.5:7b
```

The embedding, reranker and NLI models (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`,
`cross-encoder/nli-deberta-v3-base`) download automatically from Hugging Face on first use (~1.5 GB).

**Using an API instead of Ollama.** Edit `llm` and/or `judge` in `config.yaml`:

```yaml
judge:
  provider: openai-compatible
  base_url: https://api.openai.com/v1
  api_key: ${OPENAI_API_KEY}
  model: gpt-4o-mini
```

Any OpenAI-compatible server works the same way (Azure OpenAI, Groq, Together, vLLM, LM Studio).

### 2.2 RQ2: run the comparison

```bash
python -m harag check          # verifies the LLM endpoints and models load
python -m harag ingest         # builds data/index from data/corpus
python -m harag ask "How long is the 2FA check up period?" --compare

python -m harag calibrate      # runs A and B on the calibration split, fits confidence weights + threshold
python -m harag evaluate       # runs A, B, C, D on the test split, judges, writes the RQ2 report
streamlit run app.py           # demo UI
```

`bash scripts/run_experiment.sh` runs all of this plus the RQ1/RQ3 exports, and saves package versions and
the Ollama model list to `results/`. After `pip install -e .`, `harag ...` is a shortcut for `python -m harag ...`.

Output in `results/test/`: `report.md`, `summary.csv`, `summary.json`, `per_question.csv`, `figures/` and
`runs/<config>.jsonl` (every answer with retrieved passages, claims, verdicts, signals and timings).

### 2.3 RQ1 and RQ3: human labelling

```bash
python -m harag rq1-export     # every claim of the test answers -> results/rq1/claims_to_label.csv
python -m harag rq3-export     # every answer the gate judges     -> results/rq3/answers_to_label.csv
```

Label in the app (**Annotate** tab: one item at a time, each annotator gets their own file in
`results/rq1/` or `results/rq3/`) or in a copy of the CSV:

- RQ1 `human_label`: `supported` / `unsupported` / `contradicted` (judge the claim only against the
  passages shown; `unclear` or empty is excluded).
- RQ3 `human_correctness`: `correct` / `partially_correct` / `incorrect` (compare with the official reference
  answer and evidence; any substantive answer to an unanswerable question is incorrect).

Annotators never see a verifier verdict or a confidence score. Then:

```bash
python -m harag rq1-eval results/rq1/labels_<annotator>.csv [--second results/rq1/labels_<other>.csv]
python -m harag rq3-eval results/rq3/labels_<annotator>.csv [--second ...] [--partial incorrect|correct|exclude]
```

RQ1 compares the verifiers listed under `rq1.verifiers` in `config.yaml` (NLI, LLM judge with the generator
model, LLM judge with the judge model, lexical baseline) on exactly the same claims. A second annotator on
a subset gives inter-annotator agreement.

### 2.4 Optional: official RAGAS scores

```bash
pip install -r requirements-ragas.txt      # or: pip install -e ".[ragas]"
python -m harag ragas -c A                 # and -c B; writes results/test/ragas_<config>.csv
```

`rq3-eval` automatically adds the RAGAS library's faithfulness and answer relevancy as extra predictors when
these files exist. Written for ragas 0.2.x; if an import fails with a newer version, adjust the imports in
`harag/evaluation/ragas_eval.py`.

---

## 3. Metrics

**RQ2** (per configuration, judged on the test split)

| Metric | Definition |
| --- | --- |
| Faithfulness | supported claims / all claims, judged against the retrieved passages (RAGAS definition) |
| Answer relevancy | mean cosine similarity between the question and questions the judge generates from the answer (RAGAS definition) |
| Hallucination rate | shown answers with at least one unsupported claim / all questions (abstaining is never a hallucination) |
| Hallucination rate (answered) | shown hallucinated answers / shown answers |
| Hallucination reduction | (rate of A − rate of X) / rate of A |
| Coverage | answerable questions that receive an answer |
| Accuracy | judge agreement with the reference answer on answerable questions |
| Abstains on unanswerable | unanswerable questions where the system abstains |
| Detected / repaired | drafts in which the verifier detected a hallucination / answers the repair step rewrote |
| Latency, LLM calls, tokens | cost per question (cached calls replayed with their originally measured latency) |

Paired statistics against A: McNemar exact test, bootstrap 95% CI for the difference in hallucination rate,
Wilcoxon signed-rank test on faithfulness.

**RQ1**: positive class = claim not supported (unsupported or contradicted). Precision, recall, F1 with
bootstrap 95% CIs, specificity, balanced accuracy, Cohen's κ, MCC; 3-class confusion matrix and macro-F1;
answer-level detection; ROC/PR and AUROC for verifiers with a continuous score; inter-annotator κ.

**RQ3**: target = human-judged correct. AUROC with bootstrap CIs and Spearman ρ (ordinal label) for R, S, F,
AR, the calibrated composite C and an equal-weight mean; paired bootstrap tests of C against each component;
standardised logistic-regression coefficients with CIs; repeated stratified k-fold CV AUROC of the full model,
of each component alone and of the model without each component (contribution); Brier score, ECE and
accuracy–coverage of C; LLM judge vs human correctness κ.

## 4. Using another help centre or your own documents

1. Put documents (.md, .txt, .pdf, .docx) in `data/corpus/` (or point `corpus_dir` elsewhere) and run `ingest`.
2. For non-English documents (e.g. Hungarian), set `embeddings.model: BAAI/bge-m3`, `query_prefix: ""`,
   `reranker.model: BAAI/bge-reranker-v2-m3`, and use a multilingual NLI model or `verification.method: llm`.
3. Write questions in `data/eval/questions.jsonl` (one JSON object per line, as produced by `make_questions.py`):
   `id`, `question`, `reference` (null if unanswerable), `evidence`, `answerable`, `type`, `topic`,
   `source_docs`, `split` (`calib` for about a third, otherwise `test`).

## 5. Settings worth experimenting with

All in `config.yaml`: `retrieval.top_n`, `chunking.chunk_size`/`overlap`, `verification.method` (`nli` vs
`llm`), `verification.max_repair_rounds`, `confidence.method` (`weighted` vs `logistic`),
`confidence.relevancy` (`llm` RAGAS method vs `embedding`), `calibration.strategy` (`coverage` vs `youden`) and
`min_coverage`, `confidence.flag_band` (show borderline answers with a warning instead of abstaining).

## 6. Repository structure

```
harag/                      Python package
  config.py                 YAML config with inheritance and ${ENV} expansion
  documents.py              loading + section-aware chunking (code blocks kept whole)
  embeddings.py             sentence-transformers / OpenAI-compatible / TF-IDF embedders
  vectorstore.py            persistent NumPy vector index
  reranker.py               cross-encoder reranker
  llm.py                    OpenAI-compatible client with cache and cost tracking; demo LLM for tests
  prompts.py                every prompt used (quote these in an appendix)
  verifier.py               claim extraction + NLI / LLM / lexical verifiers
  confidence.py             R, S, F, AR and the composite score C
  pipeline.py               RAGSystem and configurations A-D
  cli.py                    command-line interface
  evaluation/
    runner.py, judge.py     RQ2: runs configurations, LLM-as-a-judge
    metrics.py, report.py   RQ2: metrics, statistical tests, figures, report
    calibration.py          fits confidence weights and threshold
    claims_study.py         RQ1: claim-level verification vs human labels
    correctness_study.py    RQ3: confidence components vs human correctness
    ragas_eval.py           optional RAGAS cross-check
app.py                      Streamlit demo and annotation UI
config.yaml                 main configuration (Ollama + Hugging Face models)
config.offline.yaml         offline smoke-test profile
tools/
  build_github_docs_corpus.py  builds data/corpus from the github/docs repository
data/
  corpus/                   53 GitHub Docs articles (CC BY 4.0)
  corpus_sources.csv        article -> official URL, licence, source commit
  eval/                     evaluation questions + the script that builds and validates them
docs/
  RESEARCH_DESIGN.md        research questions -> methods -> commands -> outputs
  PROJECT_DOCUMENTATION.md  technical documentation
  architecture.png          architecture diagram
scripts/
  run_offline_demo.sh       end-to-end smoke test without models
  run_experiment.sh         full experiment with real models
tests/                      unit tests (no models needed)
.github/workflows/tests.yml CI: lint, unit tests and offline smoke test on every push
requirements*.txt, environment.yml, pyproject.toml
```

Generated folders (`data/index*/`, `results*/`, `.cache/`) are ignored by git.

## 7. Reproducibility notes

- Temperature 0, fixed seed, and a cached LLM response for every prompt. Record the exact model tags
  (`ollama list`) and package versions (`pip freeze`) with your results; `run_experiment.sh` does this.
- Ollama model tags can be updated in place. Pin them or note the digest.
- The corpus is pinned to a github/docs commit (see `data/corpus_sources.csv`); rebuilding from a newer
  commit can change article text, so re-run `make_questions.py` to re-validate the evidence quotes.
- Calibration and test questions never overlap; human labels are collected blind.

## 8. Troubleshooting

| Problem | Fix |
| --- | --- |
| `Cannot reach LLM endpoint` | Start Ollama (`ollama serve`) and check `base_url`; run `python -m harag check` |
| `HTTP 400 ... response_format` | The client retries without JSON mode automatically; or set `json_mode: false` |
| Newer OpenAI models reject `max_tokens`/`temperature` | Use models such as gpt-4o-mini, or edit the payload in `harag/llm.py` |
| `Index was built with ... Re-run ingest` | The embedding model changed; run `ingest` again |
| Slow NLI on CPU | Lower `retrieval.top_n`, or switch `verification.method` to `llm` |
| Calibration warns "only one class" | The calibration split has no hallucinated (or no grounded) answers; add harder or unanswerable questions |
| `rq1-eval` skips the `nli` verifier | `sentence-transformers` is not installed (`pip install -r requirements.txt`) |

## Licence and attribution

The help-centre articles in `data/corpus/` are from [GitHub Docs](https://docs.github.com) by GitHub, Inc.,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); they were converted to plain
Markdown (templating resolved, links and images removed). Each article's source is listed in
`data/corpus_sources.csv`.
