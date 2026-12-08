"""Unit tests (no models or internet needed).  Run:  python -m pytest -q"""
from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from harag.config import load_settings
from harag.confidence import ConfidenceScorer
from harag.documents import chunk_document
from harag.evaluation import claims_study, correctness_study
from harag.evaluation.calibration import fit_calibration
from harag.evaluation.metrics import compare, expected_calibration_error, summarize
from harag.llm import OpenAICompatibleLLM, ResponseCache, parse_json
from harag.pipeline import RAGSystem, ingest
from harag.textutils import ABSTAIN_TOKEN, is_abstention, split_sentences, strip_citations
from harag.verifier import LexicalVerifier

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ text + documents

def test_split_sentences_keeps_citations_and_decimals():
    s = split_sentences("The rate is 0.30 EUR per km. [1] In London it is 220 EUR. [1, 2]")
    assert s == ["The rate is 0.30 EUR per km. [1]", "In London it is 220 EUR. [1, 2]"]
    assert strip_citations(s[1]) == "In London it is 220 EUR."


def test_abstention_detection():
    assert is_abstention(ABSTAIN_TOKEN)
    assert is_abstention("I don't know based on the context.")
    assert not is_abstention("Employees get 25 days of leave. [1]")


def test_chunking_tracks_sections():
    text = "# Policy\n\n## Leave\n\n" + "Word " * 50 + "\n\n## Sick\n\nCall before 10:00."
    chunks = chunk_document("p.md", text, chunk_size=30, overlap=5)
    assert {c.section for c in chunks} == {"Leave", "Sick"}
    assert all(c.text.startswith("[Policy") for c in chunks)


def test_code_fences_are_not_headings():
    text = "# Guide\n\n## Setup\n\n1. Start the agent.\n\n   ```shell\n   # start the ssh-agent\n   eval x\n   ```\n"
    chunks = chunk_document("g.md", text)
    assert [c.section for c in chunks] == ["Setup"]
    assert "Code: # start the ssh-agent ; eval x" in chunks[0].text


def test_question_set_evidence_is_verbatim_in_official_docs():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mq", ROOT / "data" / "eval" / "make_questions.py")
    mq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mq)
    assert mq.validate() == []
    assert sum(q[4] == "unanswerable" for q in mq.QUESTIONS) >= 20


# ------------------------------------------------------------------ verification + confidence

def test_lexical_verifier_catches_wrong_number():
    ctx = ["Employees may carry over a maximum of 5 unused leave days. Bereavement leave is 3 days."]
    v = LexicalVerifier().verify(["Employees may carry over a maximum of 8 unused leave days.",
                                  "Employees may carry over a maximum of 5 unused leave days."], ctx)
    assert [c.label for c in v.claims] == ["unsupported", "supported"]
    assert v.faithfulness == 0.5


def test_confidence_weighted_and_logistic(tmp_path):
    sc = ConfidenceScorer({"method": "weighted", "threshold": 0.6, "flag_band": 0.1,
                           "weights": {"retrieval": 1, "similarity": 1, "faithfulness": 2, "relevancy": 0}})
    assert abs(sc.combine(retrieval=0.4, similarity=0.4, faithfulness=1.0, relevancy=0.0) - 0.7) < 1e-9
    assert sc.decide(0.65) == "answer" and sc.decide(0.55) == "flag" and sc.decide(0.3) == "abstain"
    cal = {"weights": {"retrieval": 0.2, "similarity": 0.2, "faithfulness": 0.4, "relevancy": 0.2},
           "logistic": {"intercept": -2.0, "coef": {"retrieval": 1.0, "similarity": 1.0, "faithfulness": 3.0,
                                                    "relevancy": 0.5}},
           "threshold_weighted": 0.5, "threshold_logistic": 0.7}
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(cal))
    lg = ConfidenceScorer({"method": "logistic"}, p)
    assert lg.threshold == 0.7
    assert abs(lg.combine(retrieval=1, similarity=1, faithfulness=1, relevancy=0) - 1 / (1 + np.exp(-3.0))) < 1e-9
    # a calibration file from the older 3-component version is ignored
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"weights": {"retrieval": 0.5, "similarity": 0.5, "faithfulness": 0}}))
    assert ConfidenceScorer({"method": "weighted"}, old).source == "config"


# ------------------------------------------------------------------ LLM client against a mock server

class _Handler(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.requests.append(body)
        if "response_format" in body and body.get("model") == "no-json-mode":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "response_format not supported"}')
            return
        reply = {"choices": [{"message": {"content": '```json\n{"claims": ["a", "b"]}\n```'}}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_openai_compatible_client_caching_and_json_fallback(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        cache = ResponseCache(tmp_path / "c.sqlite")
        llm = OpenAICompatibleLLM(base, "m1", api_key="k", cache=cache)
        msgs = [{"role": "user", "content": "hi"}]
        assert llm.chat_json(msgs) == {"claims": ["a", "b"]}
        assert _Handler.requests[-1]["response_format"] == {"type": "json_object"}
        assert llm.stats.calls == 1 and llm.stats.prompt_tokens == 11
        n = len(_Handler.requests)
        llm.chat_json(msgs)  # second identical call -> cache
        assert len(_Handler.requests) == n and llm.stats.cached_calls == 1
        # endpoint without JSON mode: client retries without response_format
        llm2 = OpenAICompatibleLLM(base, "no-json-mode", cache=ResponseCache(None))
        assert llm2.chat_json(msgs) == {"claims": ["a", "b"]}
        assert "response_format" not in _Handler.requests[-1]
    finally:
        server.shutdown()


def test_parse_json_tolerates_prose():
    assert parse_json('Sure! {"label": "correct"} hope this helps') == {"label": "correct"}
    assert parse_json("not json") == {}


# ------------------------------------------------------------------ pipeline (offline profile)

def _offline_settings(tmp_path):
    shutil.copy(ROOT / "config.yaml", tmp_path / "config.yaml")
    shutil.copy(ROOT / "config.offline.yaml", tmp_path / "config.offline.yaml")
    shutil.copytree(ROOT / "data" / "corpus", tmp_path / "data" / "corpus")
    shutil.copytree(ROOT / "data" / "eval", tmp_path / "data" / "eval")
    return load_settings(tmp_path / "config.offline.yaml")


def test_pipeline_detects_and_repairs_injected_hallucinations(tmp_path):
    settings = _offline_settings(tmp_path)
    info = ingest(settings)
    assert info["documents"] == 53
    rag = RAGSystem(settings)
    questions = [json.loads(l) for l in (tmp_path / "data" / "eval" / "questions.jsonl").open(encoding="utf-8")]
    checked = 0
    for q in questions[:60]:
        a = rag.answer(q["question"], "A")
        assert a.llm_calls == 1  # analysis-only work (verification, relevancy) is not counted for the baseline
        if not a.hallucination_detected:
            continue
        b = rag.answer(q["question"], "B")
        assert b.repaired and b.llm_calls >= 2
        assert b.model_abstained or b.verification["faithfulness"] == 1.0  # repair keeps only supported claims
        assert set(b.signals) == {"retrieval", "similarity", "faithfulness", "relevancy", "confidence"}
        checked += 1
    assert checked >= 3  # the demo LLM injects errors into roughly a third of the answers


# ------------------------------------------------------------------ metrics + calibration

def _row(qid, cfg, answered, halluc, answerable=True, conf=0.5, faith=1.0):
    return {"question_id": qid, "config": cfg, "answered": answered, "answerable": answerable,
            "model_abstained": not answered, "decision": "answer" if answered else "abstain", "repaired": False,
            "judge": {"hallucinated": halluc if answered else None, "faithfulness": faith if answered else None,
                      "relevancy": 0.8 if answered else None, "correctness_score": 1.0 if answered and not halluc else 0.0},
            "signals": {"confidence": conf, "retrieval": conf, "similarity": conf, "faithfulness": faith,
                        "relevancy": conf},
            "latency_s": 1.0, "llm_calls": 1, "prompt_tokens": 10, "completion_tokens": 5}


def test_summarize_and_compare():
    a = [_row("q1", "A", True, True, conf=0.2, faith=0.5), _row("q2", "A", True, False, conf=0.9),
         _row("q3", "A", True, True, answerable=False, conf=0.3, faith=0.0)]
    d = [_row("q1", "D", False, None), _row("q2", "D", True, False, conf=0.9), _row("q3", "D", False, None, answerable=False)]
    sa, sd = summarize(a), summarize(d)
    assert abs(sa["hallucination_rate"] - 2 / 3) < 1e-9 and sd["hallucination_rate"] == 0
    assert sd["unanswerable_abstention"] == 1.0 and sa["auroc_confidence"] == 1.0
    c = compare(a, d, n_boot=200)
    assert c["fixed"] == 2 and c["introduced"] == 0 and c["hallucination_reduction"] == 1.0


def test_calibration_learns_faithfulness_weight():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        halluc = bool(i % 3 == 0)
        f = float(rng.uniform(0, 0.5) if halluc else rng.uniform(0.6, 1.0))
        r = _row(f"q{i}", "A", True, halluc, faith=f, conf=0.5)
        r["signals"]["retrieval"] = float(rng.uniform())  # pure noise
        rows.append(r)
    cal = fit_calibration(rows, "coverage", 0.8)
    assert cal["weights"]["faithfulness"] > cal["weights"]["retrieval"]
    assert cal["auroc_fit"]["faithfulness"] > 0.95
    assert 0 < cal["threshold_weighted"] < 1


def test_ece_perfect_calibration_is_zero():
    assert expected_calibration_error([1.0, 1.0, 0.0], [1, 1, 0]) == 0.0


# ------------------------------------------------------------------ RQ1 and RQ3 studies

def test_rq1_claim_study_scores_verifiers_against_human_labels(tmp_path):
    ctx = ["Recovery codes: if you've used all 16 recovery codes, you can generate another list of codes."]
    items = [
        {"claim_id": "c1", "answer_id": "a1", "question_id": "q1", "source": "baseline draft", "question": "q",
         "answer": "x", "claim": "You can generate another list of codes after using all 16 recovery codes.", "contexts": ctx},
        {"claim_id": "c2", "answer_id": "a1", "question_id": "q1", "source": "baseline draft", "question": "q",
         "answer": "x", "claim": "You get 20 recovery codes.", "contexts": ctx},
        {"claim_id": "c3", "answer_id": "a2", "question_id": "q2", "source": "baseline draft", "question": "q",
         "answer": "y", "claim": "Contractors can request extra recovery codes from GitHub Support.", "contexts": ctx},
        {"claim_id": "c4", "answer_id": "a2", "question_id": "q2", "source": "baseline draft", "question": "q",
         "answer": "y", "claim": "You can generate another list of recovery codes.", "contexts": ctx},
    ]
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    labels = tmp_path / "labels.csv"
    labels.write_text("claim_id,human_label\nc1,supported\nc2,contradicted\nc3,unsupported\nc4,supported\n",
                      encoding="utf-8")
    s = claims_study.evaluate(manifest, [labels], {"lexical": LexicalVerifier()}, tmp_path / "out", n_boot=50)
    b = s["verifiers"]["lexical"]["binary"]
    assert (b["tp"], b["fp"], b["fn"], b["tn"]) == (2, 0, 0, 2) and b["f1"] == 1.0
    assert s["verifiers"]["lexical"]["answer_level"]["n"] == 2
    assert (tmp_path / "out" / "rq1_report.md").exists()


def test_rq3_correctness_study_finds_the_informative_component(tmp_path):
    rng = np.random.default_rng(1)
    items, rows = [], ["item_id,human_correctness"]
    for i in range(120):
        correct = i % 2 == 0
        sig = {"retrieval": float(rng.uniform()), "similarity": float(rng.uniform()),
               "faithfulness": float(np.clip(rng.normal(0.8 if correct else 0.4, 0.15), 0, 1)),
               "relevancy": float(rng.uniform())}
        sig["confidence"] = float(np.mean(list(sig.values())))
        items.append({"item_id": f"i{i}", "question_id": f"q{i}", "configs": ["A"], "answerable": True,
                      "signals": sig, "judge_correctness": "correct" if correct else "incorrect"})
        rows.append(f"i{i},{'correct' if correct else 'incorrect'}")
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    labels = tmp_path / "labels.csv"
    labels.write_text("\n".join(rows) + "\n", encoding="utf-8")
    s = correctness_study.evaluate(manifest, [labels], tmp_path / "out", n_boot=100, repeats=2)
    assert s["discrimination"]["faithfulness"]["auroc"] > 0.9
    assert s["component_ranking_by_contribution"][0] == "faithfulness"
    assert s["judge_vs_human"]["kappa_3class"] == 1.0
    json.loads((tmp_path / "out" / "rq3_summary.json").read_text())  # strict JSON
