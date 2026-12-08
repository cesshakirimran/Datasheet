"""Unit and integration tests (no models, Ollama or internet needed).  Run:  python -m pytest -q"""
from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from harag import prompts
from harag.config import load_settings
from harag.confidence import composite, confidence_group, to_unit
from harag.documents import Document, fixed_token_chunks, get_tokenizer
from harag.evaluation.analysis import rq1, rq2, rq3
from harag.evaluation.annotation import stratified_sample
from harag.llm import DemoLLM, OllamaLLM, ResponseCache, parse_json
from harag.queries import load_queries, validate_queries
from harag.sources.zendesk import fetch_help_center, html_to_text
from harag.textutils import is_abstention, split_sentences, strip_citations
from harag.verifier import LLMVerifier

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ text, documents, source

def test_split_sentences_keeps_citations_and_decimals():
    s = split_sentences("The rate is 0.30 EUR per km. [1] In London it is 220 EUR. [1, 2]")
    assert s == ["The rate is 0.30 EUR per km. [1]", "In London it is 220 EUR. [1, 2]"]
    assert strip_citations(s[1]) == "In London it is 220 EUR."


def test_not_found_message_is_an_abstention():
    assert is_abstention(prompts.NOT_FOUND)
    assert not is_abstention("Click Export and choose RIS. [1]")


def test_fixed_token_chunks_have_exact_size_and_overlap():
    text = "# Exporting records\n" + " ".join(f"word{i}" for i in range(600))
    tok = get_tokenizer("regex")
    chunks = fixed_token_chunks(Document("d1", "Exporting", text, "https://x/1"), tok, 256, 50)
    sizes = [c.n_tokens for c in chunks]
    assert sizes[:-1] == [256] * (len(sizes) - 1) and sizes[-1] <= 256
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-50:] == second[:50]                      # 50-token overlap
    assert all(c.url == "https://x/1" and c.title == "Exporting" for c in chunks)


def test_html_to_text_keeps_structure_and_moves_images_to_metadata():
    html = ("<h2>Export</h2><p>Choose <b>Export</b>.</p><ol><li>Select records</li><li>Click RIS</li></ol>"
            "<table><tr><td>Format</td><td>Limit</td></tr><tr><td>RIS</td><td>1000</td></tr></table>"
            "<img src='a.png' alt='Export dialog'><script>x()</script>")
    text, images = html_to_text(html)
    assert "## Export" in text and "1. Select records" in text and "| RIS | 1000 |" in text
    assert "x()" not in text and "a.png" not in text
    assert images == [{"src": "a.png", "alt": "Export dialog"}]


class _FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code, self.headers = data, status, {}

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


class _FakeSession:
    def __init__(self):
        self.headers = {}
        base = "https://hc.example/api/v2/help_center/en-us"
        art = lambda i, **kw: {"id": i, "title": f"Article {i}", "html_url": f"https://hc.example/a/{i}",  # noqa: E731
                               "body": f"<p>Body of article {i}.</p>", "section_id": 10, "draft": False,
                               "outdated": False, "label_names": [], "updated_at": "2026-01-01", **kw}
        self.pages = {
            f"{base}/categories.json": {"categories": [{"id": 1, "name": "Search"}], "next_page": None},
            f"{base}/sections.json": {"sections": [{"id": 10, "name": "Basics", "category_id": 1}], "next_page": None},
            f"{base}/articles.json": {"articles": [art(1), art(2, draft=True)], "next_page": f"{base}/articles.json?page=2"},
            f"{base}/articles.json?page=2": {"articles": [art(3), art(4, outdated=True)], "next_page": None},
        }

    def get(self, url, params=None, timeout=None):
        return _FakeResponse(self.pages[url.split("&per_page")[0].replace("?per_page=100", "")])


def test_fetch_help_center_follows_pages_and_skips_drafts(tmp_path):
    info = fetch_help_center("https://hc.example", tmp_path, delay=0, session=_FakeSession())
    rows = [json.loads(line) for line in (tmp_path / "articles.jsonl").read_text().splitlines()]
    assert [r["doc_id"] for r in rows] == ["wos-1", "wos-3"]
    assert rows[0]["category"] == "Search" and rows[0]["section"] == "Basics"
    assert info["skipped"]["draft"] == 1 and info["skipped"]["outdated"] == 1


# ------------------------------------------------------------------ LLM client (mock Ollama server)

class _Ollama(BaseHTTPRequestHandler):
    payloads: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Ollama.payloads.append(body)
        content = '{"verdicts": [{"id": 1, "label": "supported"}]}' if body.get("format") == "json" else "An answer. [1]"
        out = json.dumps({"message": {"content": content}, "prompt_eval_count": 3900, "eval_count": 7}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_ollama_client_sends_options_caches_and_warns(tmp_path):
    srv = HTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OllamaLLM(f"http://127.0.0.1:{srv.server_port}/v1", "qwen2.5:7b-instruct-q4_K_M", seed=7, num_ctx=4096,
                        max_tokens_by_task={"generate": 400}, cache=ResponseCache(tmp_path / "c.sqlite"))
        msgs = [{"role": "user", "content": "q"}]
        assert llm.chat(msgs, task="generate") == "An answer. [1]"
        assert llm.chat(msgs, task="generate") == "An answer. [1]"        # second call from the cache
        assert llm.chat_json(msgs, task="verify_claims", max_tokens=50)["verdicts"][0]["label"] == "supported"
    finally:
        srv.shutdown()
    p = _Ollama.payloads
    assert len(p) == 2 and p[0]["options"] == {"temperature": 0.0, "seed": 7, "num_ctx": 4096, "num_predict": 400}
    assert p[1]["format"] == "json" and p[1]["options"]["num_predict"] == 50
    assert llm.stats.calls == 2 and llm.stats.cached_calls == 1 and llm.stats.prompt_tokens == 3 * 3900
    assert llm.by_task["generate"].context_warnings == 2                  # 3900 + 400 > 4096


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"claims": ["a"]}\n```') == {"claims": ["a"]}
    assert parse_json("Sure! {\"x\": 1} hope this helps") == {"x": 1}


def test_llm_verifier_treats_missing_verdicts_as_unsupported():
    class Fake(DemoLLM):
        def chat(self, messages, **kw):
            return json.dumps({"verdicts": [{"id": 1, "label": "Supported"}, {"id": 3, "label": "contradicted"}]})

    v = LLMVerifier(Fake()).verify(["a", "b", "c"], ["ctx"])
    assert [c.label for c in v.claims] == ["supported", "unsupported", "contradicted"]
    assert v.parse_failed and v.detected and [c.claim_id for c in v.claims] == ["c1", "c2", "c3"]


# ------------------------------------------------------------------ confidence

def test_confidence_formula_and_groups():
    assert to_unit(-1) == 0 and to_unit(1) == 1 and to_unit(0.5) == 0.75
    assert composite({"RR": 0.8, "SS": 0.6, "F": 1.0, "AR": 0.6}) == 0.75
    assert composite({"RR": 0.8, "SS": 0.6, "F": None, "AR": 0.6}) is None
    assert composite({"RR": 0.8, "SS": 0.6, "F": 1.0, "AR": 0.6}, ("RR", "SS", "AR")) == np.mean([0.8, 0.6, 0.6])
    assert [confidence_group(x) for x in (0.0, 0.33, 0.331, 0.66, 0.661, 1.0)] == \
           ["low", "low", "medium", "medium", "high", "high"]


# ------------------------------------------------------------------ queries and sampling

def test_query_validation_finds_problems():
    good = {"query_id": "Q01", "split": "main", "query_type": "factual", "query": "How?", "reference_answer": "So.",
            "source_urls": ["https://hc.example/a/1"], "information_points": ["So."], "notes": ""}
    bad = dict(good, query_id="Q01", query_type="opinion", information_points=[], source_urls=["elsewhere"])
    errors, _ = validate_queries([good, bad], "https://hc.example", strict_counts=False)
    text = " ".join(errors)
    assert "used 2 times" in text and "query_type" in text and "information_points" in text and "not a URL" in text


def test_example_queries_are_valid():
    qs = load_queries(ROOT / "examples/github_docs/queries.csv")
    errors, _ = validate_queries(qs, "https://docs.github.com")
    assert not errors


def test_stratified_sample_is_proportional_and_reproducible():
    qs = [{"query_id": f"Q{i:02d}", "query_type": t} for i, t in enumerate(["factual"] * 30 + ["procedural"] * 20 +
                                                                        ["multi_document"] * 10)]
    s1, s2 = stratified_sample(qs, 30, 42), stratified_sample(qs, 30, 42)
    assert s1 == s2
    counts = {t: sum(q["query_type"] == t for q in s1) for t in ("factual", "procedural", "multi_document")}
    assert counts == {"factual": 15, "procedural": 10, "multi_document": 5}


# ------------------------------------------------------------------ analysis formulas

def _labels():
    recs = {"R1": {"query_id": "q1", "pipeline": "baseline", "query_type": "factual", "correct": 0},
            "R2": {"query_id": "q1", "pipeline": "hallucination_aware", "query_type": "factual", "correct": 1},
            "R3": {"query_id": "q2", "pipeline": "baseline", "query_type": "procedural", "correct": 1},
            "R4": {"query_id": "q2", "pipeline": "hallucination_aware", "query_type": "procedural", "correct": 0}}
    claims = {  # system vs human on the baseline (initial) responses
        "R1-C1": {"record_id": "R1", "system_claim_id": "c1", "system_label": "unsupported", "human_label": "contradicted"},
        "R1-C2": {"record_id": "R1", "system_claim_id": "c2", "system_label": "supported", "human_label": "unsupported"},
        "R3-C1": {"record_id": "R3", "system_claim_id": "c1", "system_label": "contradicted", "human_label": "supported"},
        "R3-C2": {"record_id": "R3", "system_claim_id": "c2", "system_label": "supported", "human_label": "supported"},
        "R2-C1": {"record_id": "R2", "system_claim_id": "r1", "system_label": "supported", "human_label": "supported"},
        "R4-C1": {"record_id": "R4", "system_claim_id": "c1", "system_label": "contradicted", "human_label": "supported"},
        "R4-C2": {"record_id": "R4", "system_claim_id": "c2", "system_label": "supported", "human_label": "supported"},
    }
    points = {"R1-P1": {"record_id": "R1", "covered": 1}, "R1-P2": {"record_id": "R1", "covered": 0},
              "R2-P1": {"record_id": "R2", "covered": 1}, "R2-P2": {"record_id": "R2", "covered": 1},
              "R3-P1": {"record_id": "R3", "covered": 1}, "R4-P1": {"record_id": "R4", "covered": 1}}
    return {"records": recs, "claims": claims, "points": points,
            "key": {"sampled_query_ids": ["q1", "q2"], "seed": 1, "n_queries": 2, "by_type": {}}}


def test_rq1_precision_recall_f1():
    r = rq1(_labels())
    assert r["n_claims"] == 4 and r["confusion_binary"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5
    assert r["duplicate_label_consistency"] == {"pairs": 2, "identical": 2}   # q2 c1/c2 labelled twice


def _record(qid, c, ind):
    return {"query_id": qid, "query_type": "factual", "baseline": {"ragas": {"F": 0.5, "AR": 0.6}},
            "hallucination_aware": {"ragas": {"F": 1.0, "AR": 0.7}, "hallucination_detected": True,
                                    "repair_attempted": True, "post_repair_verification": {"detected": False},
                                    "final_is_not_found": False, "confidence": {"C": c, **ind}},
            "timings": {}, "usage": {}, "latency": {"baseline_s": 1, "hallucination_aware_s": 2}}


def test_rq2_rates_and_rq3_ablation():
    labels = _labels()
    records = [_record("q1", 0.8, {"RR": 0.9, "SS": 0.8, "F": 0.7, "AR": 0.8}),
               _record("q2", 0.4, {"RR": 0.2, "SS": 0.5, "F": 0.6, "AR": 0.3})]
    r2 = rq2(records, labels)
    hb, hh = r2["human"]["baseline"], r2["human"]["hallucination_aware"]
    assert hb["HR"] == 50.0 and hh["HR"] == 0.0 and r2["human"]["HR_reduction_pp"] == 50.0
    assert hb["AC"] == 100 * 2 / 3 and hh["AC"] == 100.0
    assert r2["ragas"]["all_main"]["baseline"]["F"] == 0.5 and r2["ragas"]["all_main"]["hallucination_aware"]["F"] == 1.0
    r3 = rq3(records, labels)
    assert r3["n"] == 2 and r3["AUROC"] == 1.0
    f_row = next(a for a in r3["ablation"] if a["removed"] == "F")
    assert f_row["AUROC"] == 1.0 and f_row["delta_AUROC"] == 0.0
    assert {g["group"]: g["n"] for g in r3["reliability"]} == {"low": 0, "medium": 1, "high": 1}


# ------------------------------------------------------------------ end to end (offline profile)

def test_offline_end_to_end(tmp_path):
    from harag.cli import main

    cfg = tmp_path / "config.offline.yaml"
    text = (ROOT / "config.offline.yaml").read_text()
    for key in ("index_dir", "results_dir", "cache_path"):
        text = "\n".join(f"{key}: {tmp_path / key}" if line.startswith(f"{key}:") else line for line in text.splitlines())
    shutil.copy(ROOT / "config.yaml", tmp_path / "config.yaml")
    text = text.replace("examples/", f"{ROOT}/examples/")
    cfg.write_text(text)
    a = ["--config", str(cfg)]
    main(a + ["ingest"])
    main(a + ["pilot", "--limit", "3"])
    main(a + ["run"])
    main(a + ["annotation-export", "--n", "12"])
    main(a + ["synthetic-labels"])
    main(a + ["analyse"])
    res = tmp_path / "results_dir"
    records = [json.loads(x) for x in (res / "main/records.jsonl").read_text().splitlines()]
    assert len(records) == 60
    for r in records:
        ha = r["hallucination_aware"]
        assert r["baseline"]["final_answer"] == r["initial_answer"]
        if not ha["repair_attempted"]:
            assert ha["final_answer"] == r["initial_answer"] and r["baseline"]["ragas"]["reused_from_ha"]
        assert ha["confidence"]["C"] is None or 0 <= ha["confidence"]["C"] <= 1
        assert len(r["retrieved"]) == 5
    out = json.loads((res / "analysis/results.json").read_text())
    assert out["rq3"]["n"] == 12 and len(out["rq3"]["ablation"]) == 4
    report = (res / "analysis/report.md").read_text()
    assert "SYNTHETIC" in report and "RQ1" in report and "HR reduction" in report
    key = json.loads((res / "annotation/annotation_key.json").read_text())
    assert len(key["records"]) == 24 and {r["pipeline"] for r in key["records"].values()} == {"baseline", "hallucination_aware"}
    assert (res / "pilot/pilot_report.md").exists()
