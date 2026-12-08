# Hallucination-Aware RAG Knowledge Base — Project Documentation

A working Python prototype of a question-answering assistant over an enterprise help-centre corpus (the official GitHub Docs). It detects hallucinated claims, verifies them against the retrieved documentation, repairs them, scores its confidence and abstains instead of guessing. It also contains the evaluation for research questions RQ1–RQ3.

## Overview

The prototype answers questions from official help-centre articles and reduces hallucinated answers by checking every claim against the retrieved sources before showing it.

**Problem.** Retrieval-augmented generation (RAG) grounds an LLM in company documentation, but the model can still add details the documentation does not contain, such as a wrong limit, deadline or price. In enterprise knowledge management these errors are costly because employees and customers act on them.

**Approach.** On top of a standard RAG pipeline, the system adds four mechanisms:

1. **Detection:** the answer is split into atomic claims.
2. **Context-grounded verification:** each claim is labelled supported, unsupported or contradicted against the retrieved passages, by an NLI model or an LLM judge.
3. **Repair:** unsupported claims are removed or rewritten before the answer is shown, or the system abstains.
4. **Confidence scoring:** a composite of retrieval relevance, semantic similarity, RAGAS faithfulness and RAGAS answer relevancy decides whether to answer or abstain.

**Deliverables.**

- the Python package `harag` with a command-line interface
- a Streamlit app for demos and for human annotation
- a help-centre corpus of 53 GitHub Docs articles and 137 evaluation questions
- the evaluation for RQ1, RQ2 and RQ3, including blind human-labelling workflows
- unit tests and continuous integration

## Research questions

**Main question:** how does adding hallucination detection, verification, repair and confidence scoring to a RAG pipeline affect the reliability of question answering over an enterprise help-centre corpus, compared with baseline RAG?

| | Question | Reference | Commands | Report |
| --- | --- | --- | --- | --- |
| RQ1 | How accurately does claim-level verification identify unsupported or contradicted claims, compared with human labels? | Human claim labels | `rq1-export` → label → `rq1-eval` | `results/rq1/rq1_report.md` |
| RQ2 | How does hallucination-aware RAG compare with baseline RAG on faithfulness, answer relevance, hallucination rate and coverage? | LLM judge, validated against RQ1 and RQ3 human labels | `calibrate` → `evaluate` | `results/test/report.md` |
| RQ3 | How well does the composite confidence score predict human-judged correctness, and which components contribute most? | Human correctness labels against official reference answers | `rq3-export` → label → `rq3-eval` | `results/rq3/rq3_report.md` |

[RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) gives the full procedure for each question.

## Mapping to thesis subtasks

The prototype covers the practical subtasks 4–8 of the thesis data sheet and produces the evidence for subtask 9.

| Subtask | Where it is implemented |
| --- | --- |
| 4. Prototype with semantic retrieval and answer generation | `documents.py`, `embeddings.py`, `vectorstore.py`, `reranker.py`, `pipeline.py` |
| 5. Context-grounded verification and LLM-as-a-judge | `verifier.py` (runtime), `evaluation/judge.py` (offline judge), RQ1 study |
| 6. Confidence scoring (retrieval relevance, semantic similarity, RAGAS metrics) | `confidence.py`, `evaluation/calibration.py`, RQ3 study |
| 7. Baseline vs hallucination-aware comparison | Configurations A–D, RQ2 report |
| 8. Evaluation: faithfulness, answer relevance, hallucination reduction | `evaluation/metrics.py`, `report.py`, `claims_study.py`, `correctness_study.py` |
| 9. Analysis and recommendations | Input: the RQ1, RQ2 and RQ3 reports |

## Architecture

![System architecture](architecture.png)

The grey band is the baseline RAG pipeline (configuration A). The dashed band adds detection and verification of each claim, repair, and the confidence gate. Offline evaluation reads the logged runs, fits the weights and threshold the gate uses, and exports claims and answers for human labelling.

## Components

Each stage is a separate module with one interface, so models can be swapped through `config.yaml` without code changes.

| Module | Responsibility | Default model / method |
| --- | --- | --- |
| `tools/build_github_docs_corpus.py` | Builds the corpus from the github/docs repository: resolves Liquid templating, writes clean Markdown and a source list | — |
| `documents.py` | Loads .md, .txt, .pdf, .docx; section-aware chunking (180 words, 30 overlap), code blocks kept whole | — |
| `embeddings.py` | Dense embeddings, L2-normalised so dot product = cosine similarity | BAAI/bge-small-en-v1.5 (bge-m3 for Hungarian) |
| `vectorstore.py` | Persistent exact cosine search over chunk vectors | NumPy |
| `reranker.py` | Scores (question, passage) pairs from 0 to 1; this score is also signal R | BAAI/bge-reranker-base |
| `llm.py` | OpenAI-compatible chat client with SQLite response cache, retries, token and latency tracking | Ollama llama3.1:8b (generator), qwen2.5:14b (judge) |
| `prompts.py` | All prompts: generation with citations, claim extraction, verification, repair, judge | — |
| `verifier.py` | Detection (atomic claim extraction) and verification by NLI, LLM-as-a-judge or lexical matching | cross-encoder/nli-deberta-v3-base |
| `confidence.py` | Signals R, S, F, AR and the combined score C; answer / flag / abstain decision | Weighted or logistic |
| `pipeline.py` | `RAGSystem`, configurations A–D, repair, per-stage timing and cost accounting | — |
| `evaluation/` | RQ2 runner, judge, metrics and report; calibration; RQ1 `claims_study.py`; RQ3 `correctness_study.py`; RAGAS adapter | — |
| `cli.py`, `app.py` | Command-line interface; Streamlit app with Ask, Results, Annotate and Knowledge base tabs | — |

The generator and judge can use any OpenAI-compatible endpoint: Ollama, OpenAI, Azure OpenAI, vLLM, LM Studio or Groq.

## Experimental configurations

All four configurations share the same retriever, prompt, models and questions. Any difference in results therefore comes from the hallucination-aware components alone.

| Config | Retrieval, rerank, generation | Detection + repair | Confidence gate | Purpose |
| --- | --- | --- | --- | --- |
| A. Baseline RAG | Yes | No | No | Reference point |
| B. + Verification & repair | Yes | Yes | No | Effect of detection and repair alone |
| C. + Confidence gate | Yes | Verification feeds the score only | Yes | Effect of abstention alone |
| D. Hallucination-aware RAG | Yes | Yes | Yes | Full system |

For A and B the confidence signals are still computed in "shadow" mode. This work is excluded from latency and cost. It lets the evaluation measure how well the score predicts problems in every configuration.

## Confidence scoring and calibration

The composite confidence score C combines four components, each between 0 and 1. The weights and the abstain threshold τ are fitted on a separate calibration split.

- **R (retrieval relevance):** mean reranker score of the top 3 passages. A low R means the documentation probably does not cover the question.
- **S (semantic similarity):** for each answer sentence, the best cosine similarity to a retrieved passage, averaged.
- **F (RAGAS faithfulness):** share of the answer's claims that the verifier marks as supported.
- **AR (RAGAS answer relevancy):** the LLM writes questions the answer would respond to; AR is their mean cosine similarity to the original question. Vague or off-topic answers score low.

```
C_weighted = w_R·R + w_S·S + w_F·F + w_AR·AR,   with the weights summing to 1
C_logistic = σ(b + a_R·R + a_S·S + a_F·F + a_AR·AR)
```

**Decision.** If C ≥ τ the answer is shown; otherwise the system abstains with a "no reliable answer" message. An optional band below τ shows the answer with a low-confidence warning instead.

**Calibration.** `python -m harag calibrate` runs configurations A and B on the calibration questions, has the judge label each answer grounded or hallucinated, fits a logistic regression on R, S, F and AR, and picks τ for the lowest hallucination rate that keeps at least 80% of answers (or by Youden's J). The weighted method uses the positive coefficients normalised to sum to 1.

**Runtime vs offline.** C is computed live for every answer. The LLM judge runs only offline with a different, stronger model, and RQ3 tests C on separate questions against independent human correctness labels.

## Evaluation methodology and metrics

Each research question has its own reference: RQ2 uses an LLM judge, while RQ1 and RQ3 use blind human labels that also validate the judge.

**RQ2 – baseline vs hallucination-aware RAG.** All four configurations answer the same 92 test questions; the judge grades every answer.

| Metric | Definition |
| --- | --- |
| Faithfulness | Supported claims / all claims, judged against the retrieved passages (RAGAS definition) |
| Answer relevance | Mean cosine similarity between the question and questions the judge generates from the answer (RAGAS definition) |
| Hallucination rate | Shown answers with at least one unsupported claim / all questions (abstaining never counts as a hallucination) |
| Hallucination reduction | (rate of A − rate of X) / rate of A |
| Answer coverage | Answerable questions that receive an answer |
| Also reported | Accuracy vs reference, abstention on unanswerable questions, detected and repaired shares, latency, LLM calls, tokens |

Statistics, paired by question against A: McNemar exact test, bootstrap 95% CI for the difference in hallucination rate, Wilcoxon signed-rank test on faithfulness.

**RQ1 – verification accuracy.** `rq1-export` exports every claim of the test answers (baseline drafts and repaired answers) with its retrieved passages. Annotators label each claim supported, unsupported or contradicted without seeing any verifier verdict. `rq1-eval` runs every verifier (NLI, LLM judge with the generator model, LLM judge with the judge model, lexical baseline) on exactly those claims and reports precision, recall and F1 with bootstrap CIs, Cohen's κ, MCC, the 3-class confusion matrix, answer-level detection, the NLI score's AUROC, and inter-annotator agreement.

**RQ3 – confidence vs correctness.** `rq3-export` exports the answers the gate judges, with the official reference answer and evidence quotes. Annotators label them correct, partially correct or incorrect without seeing the confidence score. `rq3-eval` reports AUROC (bootstrap CI) and Spearman ρ for R, S, F, AR and C, paired tests of C against each component, logistic-regression coefficients, cross-validated drop-one ablation (which components contribute most), calibration and the accuracy–coverage curve, plus judge-vs-human κ.

Labelling can be done in the app's Annotate tab, one item at a time, with a separate file per annotator.

## Dataset

The knowledge base is the official GitHub help centre: 53 GitHub Docs articles (about 40,000 words, 437 chunks), licensed CC BY 4.0, with 137 evaluation questions.

- **Corpus** (`data/corpus/`): two-factor authentication, passkeys, account security, personal access tokens, SSH, commit signing, billing and account settings. Built from a pinned commit of the github/docs repository; `data/corpus_sources.csv` lists each article's official URL.
- **Questions** (`data/eval/questions.jsonl`): 102 single-passage and 10 multi-passage answerable questions, each with a reference answer and verbatim evidence quotes from the official article, plus 25 unanswerable near misses (for example GitHub Pro's price, which the documentation does not state).
- **Splits:** 45 calibration questions and 92 test questions.
- **Quality check:** `make_questions.py` refuses to write the question set if any evidence quote is missing from the corpus.

To use other documentation, place it in `data/corpus/`, rerun `ingest`, and write questions in the same JSONL format.

## Installation and usage

The system runs on a laptop with Python 3.10+ and Ollama; a machine with 16 GB RAM can run the default models.

```bash
git clone https://github.com/cesshakirimran/Datasheet.git
cd Datasheet
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.1:8b && ollama pull qwen2.5:14b

python -m harag check        # verify models and endpoints
python -m harag ingest       # build the index
python -m harag calibrate    # fit confidence weights and threshold
python -m harag evaluate     # RQ2: run A-D and write the report
python -m harag rq1-export   # RQ1: claims to label
python -m harag rq3-export   # RQ3: answers to label
streamlit run app.py         # demo and Annotate tab
python -m harag rq1-eval results/rq1/labels_<name>.csv
python -m harag rq3-eval results/rq3/labels_<name>.csv
```

An offline profile (`--config config.offline.yaml`) runs the whole pipeline in about two minutes without any models. Its fake model inserts errors on purpose, so its numbers are for testing only.

## Testing status and limitations

The pipeline, the three studies and the app are tested end to end without real models; the Hugging Face model code paths still need a first run on the target machine.

| Area | Status |
| --- | --- |
| Unit tests (15) | Pass: chunking, evidence validation, verifier, confidence, detection and repair, calibration, RQ1 and RQ3 analyses, LLM client |
| Full workflow (ingest → calibrate → evaluate → RQ1/RQ3 export → eval) | Runs in the offline profile and against a mock OpenAI-compatible server, with simulated labels |
| Streamlit app, including Annotate | Code paths exercised with a stand-in Streamlit module |
| Continuous integration | GitHub Actions on every push |
| Real embedding, reranker and NLI models | Not yet run; check with `python -m harag check` |
| RAGAS adapter | Written for ragas 0.2.x; not yet run |

**Known limitations**

- The LLM judge can be biased; RQ1 and RQ3 human labels are needed to validate it.
- Faithfulness measures consistency with the retrieved passages, not whether the documentation is correct or current.
- The NLI verifier reads at most 512 tokens per passage; claims spread over several passages can be marked unsupported.
- The corpus is English-only and covers one product's help centre; results may differ for other documentation.
- Abstaining trades coverage for safety, so choosing the threshold is a business decision as well as a technical one.
