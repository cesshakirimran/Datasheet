"""Command-line interface.

    python -m harag ingest                       build the vector index from data/corpus
    python -m harag check                        test the connection to the LLMs and models
    python -m harag ask "question" [-c D] [--compare]
    python -m harag calibrate                    fit confidence weights + threshold on the calib split
    python -m harag evaluate                     RQ2: run configs A-D on the test split and write the report
    python -m harag rq1-export                   RQ1: export every claim for blind human labelling
    python -m harag rq1-eval LABELS.csv          RQ1: verifier accuracy against the human claim labels
    python -m harag rq3-export                   RQ3: export answers for blind human correctness labelling
    python -m harag rq3-eval LABELS.csv          RQ3: confidence score vs human-judged correctness
    python -m harag ragas -c A                   optional: official RAGAS library scores for saved runs

Use --config config.offline.yaml for the offline smoke-test profile.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import textwrap
from pathlib import Path

from .config import load_settings
from .pipeline import CONFIGS, RAGSystem, ingest


def _p(*args) -> None:
    print(*args, flush=True)


def _fingerprint(settings, rag: RAGSystem, judge_name: str) -> dict:
    keys = ("llm", "judge", "embeddings", "reranker", "retrieval", "verification", "chunking")
    fp = {k: settings.get(k) for k in keys}
    fp["confidence"] = rag.scorer.describe()
    fp["judge_impl"] = judge_name
    fp["questions_sha"] = hashlib.sha1(settings.path("questions_file").read_bytes()).hexdigest()[:12]
    return json.loads(json.dumps(fp, default=str))


def _prepare_run_dir(run_dir: Path, fp: dict, fresh: bool) -> None:
    meta = run_dir / "run_meta.json"
    if run_dir.exists() and (fresh or not meta.exists() or json.loads(meta.read_text()) != fp):
        if not fresh and meta.exists():
            _p(f"  settings changed since the last run -> recomputing {run_dir} (LLM responses come from cache)")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(fp, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ commands

def cmd_ingest(settings, args) -> None:
    info = ingest(settings)
    _p(f"Indexed {info['documents']} documents into {info['chunks']} chunks -> {info['index_dir']}")


def cmd_check(settings, args) -> None:
    from .llm import build_llm

    ok = True
    for name in ("llm", "judge"):
        cfg = settings[name]
        try:
            llm = build_llm(cfg, None)
            reply = llm.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=5,
                             task="check")
            _p(f"[ok]   {name}: {cfg.get('model')} -> {reply.strip()[:40]!r}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            _p(f"[fail] {name}: {cfg.get('model')} -> {exc}")
    try:
        rag = RAGSystem(settings, load_index=False)
        rag.embedder.embed_query("test") if settings["embeddings"]["provider"] != "tfidf" else None
        _p(f"[ok]   embeddings: {rag.embedder.describe()}  reranker: {rag.reranker.name}  "
           f"verifier: {rag.verifier.name}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        _p(f"[fail] models: {exc}")
    idx = settings.path("index_dir") / "vectors.npy"
    _p(f"[{'ok' if idx.exists() else 'todo'}] index: {idx.parent}" + ("" if idx.exists() else "  (run ingest)"))
    sys.exit(0 if ok else 1)


def _print_result(r) -> None:
    wrap = lambda t: textwrap.fill(t, 100, initial_indent="  ", subsequent_indent="  ")  # noqa: E731
    _p(f"\n=== {CONFIGS[r.config]['label']} ===")
    badge = {"answer": "ANSWER", "flag": "ANSWER (low confidence)", "abstain": "ABSTAINED"}[r.decision]
    _p(f"{badge}   C={r.signals['confidence']:.2f}  [R={r.signals['retrieval']:.2f} "
       f"S={r.signals['similarity']:.2f} F={r.signals['faithfulness']:.2f} AR={r.signals['relevancy']:.2f}]   "
       f"{r.latency_s:.2f}s, {r.llm_calls} LLM calls")
    _p(wrap(r.final_answer))
    if r.repaired:
        _p("  (hallucination detected: the draft was repaired; original draft:)")
        _p(wrap(r.draft_answer))
    for c in r.verification.get("claims", []):
        mark = {"supported": "✓", "unsupported": "?", "contradicted": "✗"}.get(c["label"], "?")
        _p(f"    {mark} {c['claim']}  ({c['label']}, {c['score']:.2f})")
    _p("  sources: " + ", ".join(f"[{i}] {h['doc_id']} › {h['section']} ({h['rerank_score']:.2f})"
                                  for i, h in enumerate(r.retrieved, start=1)))


def cmd_ask(settings, args) -> None:
    rag = RAGSystem(settings)
    configs = ["A", "D"] if args.compare else [args.c]
    results = [rag.answer(args.question, cfg, analysis=True) for cfg in configs]
    if args.json:
        _p(json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False))
        return
    for r in results:
        _print_result(r)


def _judged_runs(settings, rag, judge, split, configs, limit, fresh) -> dict:
    from .evaluation.runner import load_questions, run_config

    questions = load_questions(settings.path("questions_file"), split, limit)
    if not questions:
        raise SystemExit(f"No questions in split '{split}'")
    run_dir = settings.path("results_dir") / split / "runs"
    _prepare_run_dir(run_dir, _fingerprint(settings, rag, type(judge).__name__), fresh)
    _p(f"Running {len(questions)} questions ({split} split) x configs {', '.join(configs)}")
    return {cfg: run_config(rag, judge, questions, cfg, run_dir / f"{cfg}.jsonl") for cfg in configs}


def cmd_calibrate(settings, args) -> None:
    from .evaluation.calibration import fit_calibration, save_calibration
    from .evaluation.judge import build_judge

    rag = RAGSystem(settings)
    judge = build_judge(settings, rag.embedder)
    runs = _judged_runs(settings, rag, judge, args.split, ["A", "B"], args.limit, args.fresh)
    rows = [r for rs in runs.values() for r in rs]
    cc = settings.get("calibration", {})
    cal = fit_calibration(rows, cc.get("strategy", "coverage"), float(cc.get("min_coverage", 0.8)),
                          settings.get("seed", 42))
    path = rag._calibration_path()
    save_calibration(cal, path)
    _p(f"\nCalibration written to {path}")
    _p(f"  fitted on {cal['n_fit']} answers, {cal['grounded_share'] * 100:.0f}% grounded")
    _p(f"  weights: {cal['weights']}")
    _p(f"  threshold: weighted {cal['threshold_weighted']}, logistic {cal['threshold_logistic']}")
    _p(f"  AUROC on calibration data: {json.dumps(cal['auroc_fit'])}")
    if cal.get("note"):
        _p(f"  WARNING: {cal['note']}")
    _p("Next: python -m harag evaluate")


def cmd_evaluate(settings, args) -> None:
    from .evaluation.judge import build_judge
    from .evaluation.report import write_report

    rag = RAGSystem(settings)
    judge = build_judge(settings, rag.embedder)
    configs = args.configs or settings.get("evaluation", {}).get("configs", list(CONFIGS))
    if rag.scorer.source == "config":
        _p("Note: no calibration file found; using weights/threshold from the config. Run `calibrate` first "
           "for fitted values.")
    runs = _judged_runs(settings, rag, judge, args.split, configs, args.limit, args.fresh)
    cal_path = rag._calibration_path()
    calibration = json.loads(cal_path.read_text()) if cal_path and cal_path.exists() else None
    out_dir = settings.path("results_dir") / args.split
    res = write_report(runs, out_dir, settings, calibration, rag.scorer.describe(), type(judge).__name__, args.split)
    s = res["summary"]
    _p("")
    _p(f"{'config':<34}{'halluc':>8}{'faithf':>8}{'relev':>8}{'acc':>8}{'cover':>8}{'unans↑':>8}{'AUROC':>8}{'lat s':>8}")
    for cfg, m in s.items():
        f = lambda v, pct=True: "   –" if v is None else (f"{v * 100:7.1f}%" if pct else f"{v:8.3f}")  # noqa: E731
        _p(f"{CONFIGS[cfg]['label']:<34}{f(m['hallucination_rate'])}{f(m['faithfulness'], False)}"
           f"{f(m['answer_relevancy'], False)}{f(m['accuracy'])}{f(m['coverage'])}"
           f"{f(m['unanswerable_abstention'])}{f(m['auroc_confidence'], False)}{f(m['mean_latency_s'], False)}")
    _p(f"\nReport: {out_dir / 'report.md'}\nFigures: {out_dir / 'figures'}")


def _study_dir(settings, name: str) -> Path:
    return settings.path("results_dir") / name


def _verifiers(settings, names: list[str]) -> dict:
    from .llm import build_llm
    from .verifier import LexicalVerifier, LLMVerifier, NLIVerifier

    cache = settings.path("cache_path")
    out = {}
    for name in names:
        try:
            if name == "nli":
                v = settings["verification"]
                out[name] = NLIVerifier(v["nli_model"], float(v.get("support_threshold", 0.5)))
            elif name == "llm-generator":
                out[name] = LLMVerifier(build_llm(settings["llm"], cache, settings.get("seed", 42)))
            elif name == "llm-judge":
                out[name] = LLMVerifier(build_llm(settings["judge"], cache, settings.get("seed", 42)))
            elif name == "lexical":
                out[name] = LexicalVerifier()
            else:
                raise SystemExit(f"Unknown verifier {name}; use nli, llm-generator, llm-judge or lexical")
        except ImportError as exc:
            _p(f"  skipping verifier {name}: {exc}")
    return out


def cmd_rq1_export(settings, args) -> None:
    from .evaluation.claims_study import export_claims

    sheet, manifest = export_claims(settings.path("results_dir") / args.split / "runs", _study_dir(settings, "rq1"),
                                    args.n, settings.get("seed", 42))
    n = sum(1 for _ in manifest.open(encoding="utf-8"))
    _p(f"Exported {n} claims for labelling: {sheet}")
    _p("Each annotator works on their own copy (or in the app's Annotate tab) and fills human_label with")
    _p("supported / unsupported / contradicted (unclear or empty = excluded). Then: python -m harag rq1-eval <copy.csv>")


def cmd_rq1_eval(settings, args) -> None:
    from .evaluation.claims_study import evaluate

    out = _study_dir(settings, "rq1")
    names = args.verifiers or settings.get("rq1", {}).get("verifiers", ["nli", "llm-judge", "lexical"])
    verifiers = _verifiers(settings, names)

    def progress(name, i, n):
        sys.stderr.write(f"\r  verifier {name}: {i}/{n} answers   ")
        if i == n:
            sys.stderr.write("\n")

    labels = [Path(args.labels)] + ([Path(args.second)] if args.second else [])
    s = evaluate(out / "claims_manifest.jsonl", labels, verifiers, out,
                 int(settings.get("evaluation", {}).get("bootstrap_samples", 2000)), settings.get("seed", 42), progress)
    _p(f"\n{s['n_claims_labelled']} labelled claims · human labels {s['human_label_distribution']}")
    _p(f"{'verifier':<16}{'precision':>10}{'recall':>8}{'F1':>8}{'kappa':>8}{'macro-F1':>10}")
    for name, v in s["verifiers"].items():
        b = v["binary"]
        _p(f"{name:<16}{b['precision']:>10.3f}{b['recall']:>8.3f}{b['f1']:>8.3f}{b['kappa']:>8.3f}"
           f"{v['three_class']['macro_f1']:>10.3f}")
    _p(f"\nReport: {out / 'rq1_report.md'}")


def cmd_rq3_export(settings, args) -> None:
    from .evaluation.correctness_study import export_answers
    from .evaluation.runner import load_questions

    questions = {q["id"]: q for q in load_questions(settings.path("questions_file"), "all")}
    sheet, manifest = export_answers(settings.path("results_dir") / args.split / "runs", questions,
                                     _study_dir(settings, "rq3"))
    n = sum(1 for _ in manifest.open(encoding="utf-8"))
    _p(f"Exported {n} answers for labelling: {sheet}")
    _p("Fill human_correctness with correct / partially_correct / incorrect by comparing the system answer with")
    _p("the official reference answer and evidence. Then: python -m harag rq3-eval <copy.csv>")


def cmd_rq3_eval(settings, args) -> None:
    from .evaluation.correctness_study import evaluate

    out = _study_dir(settings, "rq3")
    split_dir = settings.path("results_dir") / args.split
    ragas = sorted(split_dir.glob("ragas_*.csv"))
    labels = [Path(args.labels)] + ([Path(args.second)] if args.second else [])
    s = evaluate(out / "answers_manifest.jsonl", labels, out, args.partial, ragas,
                 int(settings.get("evaluation", {}).get("bootstrap_samples", 2000)), seed=settings.get("seed", 42))
    _p(f"\n{s['n_items_labelled']} labelled answers · {s['label_distribution']}")
    _p(f"{'score':<34}{'AUROC':>8}  95% CI")
    for k, v in s["discrimination"].items():
        _p(f"{k:<34}{v['auroc']:>8.3f}  [{v['auroc_ci95'][0]:.3f}, {v['auroc_ci95'][1]:.3f}]")
    _p(f"Components ranked by contribution (drop-one CV): {', '.join(s['component_ranking_by_contribution'])}")
    _p(f"\nReport: {out / 'rq3_report.md'}")


def cmd_ragas(settings, args) -> None:
    from .evaluation.ragas_eval import run_ragas

    run_file = settings.path("results_dir") / args.split / "runs" / f"{args.c}.jsonl"
    out = settings.path("results_dir") / args.split / f"ragas_{args.c}.csv"
    df = run_ragas(run_file, settings, out)
    _p(df.drop(columns=[c for c in df.columns if df[c].dtype == object], errors="ignore").mean(numeric_only=True))
    _p(f"Saved {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="harag", description="Hallucination-aware RAG prototype")
    ap.add_argument("--config", default="config.yaml", help="config file (default: config.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="build the vector index")
    sub.add_parser("check", help="test LLM/model connectivity")

    a = sub.add_parser("ask", help="answer one question")
    a.add_argument("question")
    a.add_argument("-c", default="D", choices=list(CONFIGS), help="configuration (default D)")
    a.add_argument("--compare", action="store_true", help="show baseline A next to D")
    a.add_argument("--json", action="store_true")

    for name, default_split in (("calibrate", "calib"), ("evaluate", "test")):
        p = sub.add_parser(name)
        p.add_argument("--split", default=default_split, help=f"question split (default {default_split}; 'all' = every question)")
        p.add_argument("--limit", type=int, default=None, help="only the first N questions (for quick trials)")
        p.add_argument("--fresh", action="store_true", help="discard previous runs (LLM cache is kept)")
        if name == "evaluate":
            p.add_argument("--configs", nargs="+", choices=list(CONFIGS))

    e1 = sub.add_parser("rq1-export", help="RQ1: export claims for blind human labelling")
    e1.add_argument("--split", default="test")
    e1.add_argument("--n", type=int, default=None, help="uniform random sample of N claims (default: all)")
    v1 = sub.add_parser("rq1-eval", help="RQ1: verifier accuracy vs human claim labels")
    v1.add_argument("labels", help="labelled copy of results/rq1/claims_to_label.csv")
    v1.add_argument("--second", help="second annotator's labelled copy (inter-annotator agreement)")
    v1.add_argument("--verifiers", nargs="+", help="nli llm-generator llm-judge lexical (default from config)")
    e3 = sub.add_parser("rq3-export", help="RQ3: export answers for blind correctness labelling")
    e3.add_argument("--split", default="test")
    v3 = sub.add_parser("rq3-eval", help="RQ3: confidence score vs human-judged correctness")
    v3.add_argument("labels", help="labelled copy of results/rq3/answers_to_label.csv")
    v3.add_argument("--second", help="second annotator's labelled copy")
    v3.add_argument("--partial", default="incorrect", choices=["incorrect", "correct", "exclude"],
                    help="how to count partially correct answers (default: as not correct)")
    v3.add_argument("--split", default="test", help="split whose ragas_*.csv files to include, if any")

    r = sub.add_parser("ragas", help="optional RAGAS cross-check of saved runs")
    r.add_argument("-c", default="A", choices=list(CONFIGS))
    r.add_argument("--split", default="test")

    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles cannot print some symbols
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    settings = load_settings(args.config)
    {
        "ingest": cmd_ingest, "check": cmd_check, "ask": cmd_ask, "calibrate": cmd_calibrate,
        "evaluate": cmd_evaluate, "rq1-export": cmd_rq1_export, "rq1-eval": cmd_rq1_eval,
        "rq3-export": cmd_rq3_export, "rq3-eval": cmd_rq3_eval, "ragas": cmd_ragas,
    }[args.cmd](settings, args)


if __name__ == "__main__":
    main()
