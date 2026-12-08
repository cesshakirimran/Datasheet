# Research design: how the project answers the research questions

**Topic:** Design and Evaluation of a Hallucination-Aware Retrieval-Augmented Knowledge Base System for
Enterprise Knowledge Management · Business Informatics MSc, Széchenyi István University · Supervisor: Erdős Ferenc

**Main research question.** How does the incorporation of hallucination detection, verification, repair and
confidence-scoring mechanisms into a RAG pipeline affect the reliability of question answering over an
enterprise help-centre corpus compared with a baseline RAG pipeline?

| | Research question | Reference (ground truth) | Commands | Report |
| --- | --- | --- | --- | --- |
| RQ1 | How accurately does claim-level context-grounded verification identify claims that are unsupported by or contradict the retrieved context, compared with human-generated labels? | Human claim labels | `rq1-export` → label → `rq1-eval` | `results/rq1/rq1_report.md` |
| RQ2 | How does the hallucination-aware pipeline compare with the baseline in faithfulness, answer relevance, hallucination rate and answer coverage? | LLM judge (validated against the human labels of RQ1 and RQ3) | `calibrate` → `evaluate` | `results/test/report.md` |
| RQ3 | How effectively does a composite confidence score (retrieval relevance, semantic similarity, RAGAS faithfulness and answer relevancy) predict human-judged correctness, and which components contribute most? | Human correctness labels against official reference answers | `rq3-export` → label → `rq3-eval` | `results/rq3/rq3_report.md` |

## Shared setup

**Corpus.** 53 articles of the official GitHub help centre (GitHub Docs, CC BY 4.0) on two-factor
authentication, passkeys, account security, access tokens, SSH, commit signing, billing and account
settings: about 40,000 words in 437 chunks. The articles are built reproducibly from a pinned commit of
the github/docs repository (`tools/build_github_docs_corpus.py`, `data/corpus_sources.csv`).

**Questions.** 137 questions in `data/eval/questions.jsonl`:

| Type | Count | Reference |
| --- | --- | --- |
| Answerable, one passage | 102 | Reference answer + verbatim evidence quote(s) from the official article |
| Answerable, two passages or articles | 10 | Reference answer + evidence from each passage |
| Unanswerable (mostly near misses, e.g. prices, limits the docs do not state) | 25 | "Not answered by the official documentation" |

Every third question of each type is in the **calibration split** (45 questions, used only to fit the
confidence score); the other 92 form the **test split** used for all three RQs. Every evidence quote is checked
automatically against the corpus.

**System.** One retriever (bge embeddings + cross-encoder reranker), one generator prompt and fixed models
for all configurations. Configurations:

| Config | Detection + verification | Repair | Confidence gate |
| --- | --- | --- | --- |
| A Baseline RAG | – | – | – |
| B | ✓ | ✓ | – |
| C | ✓ (feeds the score) | – | ✓ |
| D Hallucination-aware RAG | ✓ | ✓ | ✓ |

- **Detection**: an LLM splits the draft answer into atomic claims; the verifier labels each claim supported,
  unsupported or contradicted against the retrieved passages. A draft with at least one non-supported claim is
  a detected hallucination.
- **Repair**: the generator rewrites the answer using only supported information, or abstains; the result is
  verified again.
- **Confidence scoring**: C combines R (mean reranker relevance of the top passages), S (answer–passage
  embedding similarity), F (RAGAS faithfulness = supported claims / claims) and AR (RAGAS answer relevancy =
  similarity between the question and questions generated from the answer). Weights and the abstain threshold
  τ are fitted on the calibration split (`calibrate`).

## RQ1 – Verification accuracy against human labels

**Items.** Every claim of the test-split answers: all claims of the baseline drafts (config A) and of the
repaired answers (config B, where a repair happened), each with the passages retrieved for its answer.
Duplicates within a question are labelled once.

**Labelling** (blind: annotators never see a verifier's verdict):

| Label | Rule | Example (context says "If you've used all 16 recovery codes, you can generate another list") |
| --- | --- | --- |
| supported | The passages state the claim or it follows directly | "After using all recovery codes you can generate new ones." |
| contradicted | The passages say something incompatible | "You get 20 recovery codes." |
| unsupported | The passages do not contain enough information, even if the claim may be true in general | "GitHub Support can send you new recovery codes." |
| unclear | Cannot decide (excluded from the analysis) | |

Judge the claim only against the shown passages, not against your own knowledge of GitHub. A second
annotator labels at least 20–30% of the claims for inter-annotator agreement (Cohen's κ).

**Compared verifiers** (same claims, same passages): NLI cross-encoder (DeBERTa-v3), LLM-as-a-judge with the
generator model, LLM-as-a-judge with the judge model, lexical-overlap baseline.

**Metrics.** Positive class = not supported. Precision, recall, F1 (bootstrap 95% CI), specificity, balanced
accuracy, Cohen's κ, MCC; 3-class confusion matrix and macro-F1 (does the verifier separate *unsupported* from
*contradicted*?); answer-level detection (answer flagged if any claim is not supported); ROC/PR curves and
AUROC for the NLI entailment score (threshold choice).

## RQ2 – Baseline vs hallucination-aware RAG

All four configurations answer the 92 test questions. The LLM judge (a different, stronger model than the
generator) grades the answer each configuration produced before the gate.

| Metric | Definition |
| --- | --- |
| Faithfulness | RAGAS faithfulness of shown answers |
| Answer relevance | RAGAS answer relevancy of shown answers |
| Hallucination rate | shown answers with ≥ 1 unsupported claim / all questions; also among shown answers only |
| Hallucination reduction | (rate A − rate X) / rate A |
| Answer coverage | answerable questions that receive an answer |
| Also reported | accuracy vs reference, abstention on unanswerable questions, detected and repaired shares, latency, LLM calls, tokens |

**Statistics.** Paired by question against A: McNemar exact test (hallucinated yes/no), bootstrap 95% CI of
the difference in hallucination rate, Wilcoxon signed-rank test on faithfulness. B and C isolate the effect of
repair and of the gate. The judge's reliability is reported from RQ1 (judge as a verifier vs human claim
labels) and RQ3 (judge correctness vs human correctness).

## RQ3 – Confidence score vs human-judged correctness

**Items.** The answers the gate has to judge: pre-gate answers of configs A and B on the test split (answers
where the model itself abstained are excluded; identical answers are labelled once).

**Labelling** (blind to C and its components), against the official reference answer and evidence quotes:

| Label | Rule |
| --- | --- |
| correct | Contains the key facts of the reference and nothing contradicting it (extra correct detail is fine) |
| partially_correct | Some key facts missing or garbled |
| incorrect | Wrong, contradicts the reference, does not answer, or gives a substantive answer to an unanswerable question |

Main analysis counts *partially correct* as not correct (`--partial incorrect`); sensitivity analyses with
`--partial correct` and `--partial exclude`.

**Analysis.**

1. Discrimination: AUROC (bootstrap 95% CI) and Spearman ρ with the ordinal label for R, S, F, AR, the calibrated
   composite C and an equal-weight mean; optional official RAGAS library scores as extra predictors.
2. Is the composite better than its parts? Paired bootstrap ΔAUROC of C against each component.
3. Which components contribute most? Logistic regression on standardised components (coefficients and odds
   ratios with bootstrap CIs) and repeated stratified 5-fold cross-validated AUROC of the full model, each
   component alone and the model without each component (drop-one contribution).
4. Usefulness for abstention: Brier score, ECE and the accuracy–coverage curve of C.

C was fitted on the calibration split with judge labels, so its evaluation on test questions against
independent human labels is out of sample.

## Labelling workload and tools

Expected size with real models: roughly 200–300 claims (RQ1) and 120–160 answers (RQ3). Both can be labelled
in the app's **Annotate** tab (one item at a time; each annotator's labels are saved to their own CSV) or in a
spreadsheet copy of the exported CSV.

## Validity notes

- Calibration and test questions are disjoint; human labels are blind to system scores.
- All configurations share retrieval, prompts and models; LLM responses are cached, so reruns are identical.
- The judge model differs from the generator to limit self-preference bias.
- Unanswerable near-miss questions test whether the system abstains instead of hallucinating.
- Faithfulness measures consistency with the retrieved passages, not whether the documentation is current.

## Data-sheet subtasks and where the repository covers them

| # | Subtask | Covered by |
| --- | --- | --- |
| 1 | Literature review of RAG, enterprise knowledge management and hallucination detection methods | Thesis text (not in this repository) |
| 2 | Analysis of existing RAG architectures and confidence-scoring approaches | Thesis text (not in this repository) |
| 3 | Design of a hallucination-aware RAG-based knowledge management system | [Architecture](PROJECT_DOCUMENTATION.md#architecture), this document |
| 4 | Prototype with semantic retrieval and answer generation | `harag/documents.py`, `embeddings.py`, `vectorstore.py`, `reranker.py`, `pipeline.py` |
| 5 | Context-grounded verification and LLM-as-a-judge evaluation | `harag/verifier.py`, `harag/evaluation/judge.py`, RQ1 study |
| 6 | Confidence scoring from retrieval relevance, semantic similarity and RAGAS metrics | `harag/confidence.py`, `harag/evaluation/calibration.py`, RQ3 study |
| 7 | Comparison of baseline and hallucination-aware RAG | Configurations A–D, RQ2 report |
| 8 | Evaluation with faithfulness, answer relevance and hallucination reduction | `harag/evaluation/metrics.py`, `report.py`, RQ1–RQ3 reports |
| 9 | Analysis of results and recommendations for enterprise KM systems | Uses the three reports |
