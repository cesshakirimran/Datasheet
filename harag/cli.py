"""Command-line interface (run `python -m harag -h`).

Typical order (thesis configuration, config.yaml):
    python -m harag fetch                     download the Web of Science Help Center articles (Zendesk API)
    python -m harag ingest                    chunk (256/50 tokens), embed with E5-base-v2, store in ChromaDB
    python -m harag check                     check Ollama, Qwen2.5, embeddings and index
    python -m harag ask "question"            one query through both pipelines
    python -m harag queries-template          Excel template for the 10 pilot + 60 main queries
    python -m harag queries-validate          check the query file
    python -m harag pilot                     run the 10 pilot queries + feasibility report
    python -m harag run                       run the 60 main queries through both pipelines
    python -m harag annotation-export         blind Excel workbook: 30 stratified queries = 60 response records
    python -m harag annotation-import FILE    read the filled workbook
    python -m harag analyse                   RQ1, RQ2, RQ3, cost/latency -> results/analysis/report.md

Use --config config.offline.yaml for the offline example (no Ollama or model downloads needed).
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .config import load_settings


def _p(*args) -> None:
    print(*args, flush=True)


def cmd_fetch(s, a) -> None:
    from .sources.zendesk import fetch_help_center

    src = s.get("source", {})
    out = s.path("corpus").parent if s.path("corpus").suffix else s.path("corpus")
    info = fetch_help_center(src["base_url"], out, src.get("locale", "en-us"), src.get("categories"),
                             src.get("sections"), a.max_articles or src.get("max_articles"),
                             bool(src.get("include_outdated", False)), src.get("exclude_labels"),
                             float(src.get("delay", 0.5)), progress=_p)
    _p(json.dumps(info, indent=2))


def cmd_ingest(s, a) -> None:
    from .ingest import ingest

    st = ingest(s)
    ch = st["chunking"]
    _p(f"{ch['documents']} articles -> {ch['chunks']} chunks ({ch['chunk_size']} tokens, overlap {ch['overlap']}, "
       f"tokenizer {ch['tokenizer']}); {st['dimensions']}-d vectors in {st['vector_store']} -> {s.path('index_dir')}")
    _p(f"chunk tokens min/median/max: {st['chunk_tokens']}; articles with images: {st['articles_with_images']}")


def cmd_check(s, a) -> None:
    ok = True
    llm = s["llm"]
    if llm.get("provider") == "ollama":
        from .llm import OllamaLLM

        o = OllamaLLM(llm.get("base_url", "http://localhost:11434"), llm["model"])
        try:
            models = o.available_models()
            present = llm["model"] in models or f"{llm['model']}:latest" in models
            _p(f"[{'ok' if present else '!!'}] Ollama reachable; model {llm['model']} "
               f"{'installed' if present else 'NOT installed -> ollama pull ' + llm['model']}")
            ok &= present
        except Exception as exc:  # noqa: BLE001
            _p(f"[!!] Ollama not reachable at {o.base}: {exc}. Start the Ollama app or `ollama serve`.")
            ok = False
    try:
        from .pipeline import HallucinationAwareRAG

        rag = HallucinationAwareRAG(s)
        hits = rag.retrieve("test query")
        _p(f"[ok] index loaded, embedder {rag.embedder.describe()}, retrieved {len(hits)} chunks")
        reply = rag.llm.chat([{"role": "user", "content": "Reply with the word ready."}], task="check", max_tokens=5)
        _p(f"[ok] LLM replied: {reply.strip()[:40]!r}")
        _p(f"[ok] RAGAS back-end: {rag.ragas.name}")
    except Exception as exc:  # noqa: BLE001
        _p(f"[!!] {type(exc).__name__}: {exc}")
        ok = False
    sys.exit(0 if ok else 1)


def cmd_ask(s, a) -> None:
    from .pipeline import HallucinationAwareRAG

    rec = HallucinationAwareRAG(s).run(a.question, evaluate_baseline=a.compare)
    if a.json:
        _p(json.dumps(rec, indent=2, ensure_ascii=False))
        return
    ha = rec["hallucination_aware"]
    w = lambda t: textwrap.fill(t, 100, initial_indent="  ", subsequent_indent="  ")  # noqa: E731
    _p("Retrieved:")
    for i, h in enumerate(rec["retrieved"], 1):
        _p(f"  [{i}] {h['similarity']:.3f}  {h['title']}  ({h['url']})")
    _p("\nBaseline answer:")
    _p(w(rec["initial_answer"]))
    _p("\nVerification:")
    for c in ha["initial_verification"]["claims"]:
        _p(f"  {c['claim_id']:<4} {c['label']:<12} {c['claim']}")
    if ha["repair_attempted"]:
        _p("\nRepaired answer:")
        _p(w(ha["final_answer"]))
        if ha.get("post_repair_verification"):
            pv = ha["post_repair_verification"]
            _p(f"  post-repair verification: {pv['n_hallucinated']}/{pv['n_claims']} claims still unsupported/contradicted")
    c = ha["confidence"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    _p(f"\nConfidence C = {fmt(c['C'])} ({c['group']})  RR {fmt(c['RR'])}  SS {fmt(c['SS'])}  F {fmt(c['F'])}  AR {fmt(c['AR'])}")
    _p("Sources: " + "; ".join(f"{x['title']} <{x['url']}>" for x in ha["sources"]))
    _p(f"Latency: baseline {rec['latency']['baseline_s']:.1f}s, hallucination-aware {rec['latency']['hallucination_aware_s']:.1f}s")


def cmd_queries_template(s, a) -> None:
    from .queries import write_template

    out = Path(a.out) if a.out else s.root / "data" / "queries" / "queries.xlsx"
    if out.exists() and not a.force:
        sys.exit(f"{out} exists; use --force to overwrite")
    write_template(out)
    _p(f"Template written: {out}  (10 pilot rows P01-P10, 60 main rows Q01-Q60)")


def cmd_queries_validate(s, a) -> None:
    from .queries import load_queries, summary, validate_queries

    path = Path(a.file) if a.file else s.path("queries_file")
    qs = load_queries(path)
    errors, warnings = validate_queries(qs, s.get("source", {}).get("base_url", ""), not a.lenient)
    _p(json.dumps(summary(qs), indent=2))
    for w in warnings:
        _p(f"warning: {w}")
    for e in errors:
        _p(f"ERROR: {e}")
    _p("OK" if not errors else f"{len(errors)} error(s)")
    sys.exit(1 if errors else 0)


def cmd_pilot(s, a) -> None:
    from .evaluation.experiment import pilot_report, run_split

    folder = run_split(s, "pilot", a.ids, a.limit, a.fresh, _p)
    _p(f"Pilot report: {pilot_report(s, folder)}")


def cmd_run(s, a) -> None:
    from .evaluation.experiment import run_split

    folder = run_split(s, "main", a.ids, a.limit, a.fresh, _p)
    _p(f"Records: {folder / 'records.jsonl'}\nNext: python -m harag annotation-export")


def cmd_annotation_export(s, a) -> None:
    from .evaluation.annotation import export_workbook
    from .evaluation.experiment import load_records

    records = load_records(s.path("results_dir") / "main")
    out_dir = s.path("results_dir") / "annotation"
    if (out_dir / "annotation_workbook.xlsx").exists() and not a.force:
        sys.exit(f"{out_dir / 'annotation_workbook.xlsx'} exists (maybe already being annotated). Use --force to overwrite.")
    n = a.n or int(s.get("annotation", {}).get("n_queries", 30))
    wb, key = export_workbook(records, s.path("queries_file"), out_dir, n, int(s.get("annotation", {}).get("seed", 42)))
    _p(f"Workbook: {wb}\nKey (do not open while annotating): {key}")


def cmd_annotation_import(s, a) -> None:
    from .evaluation.annotation import import_workbook

    out_dir = s.path("results_dir") / "annotation"
    labels, problems = import_workbook(Path(a.file), out_dir / "annotation_key.json", out_dir / "labels.json")
    for p in problems[:50]:
        _p(f"  - {p}")
    _p(f"{len(labels['records'])} responses, {len(labels['claims'])} claims, {len(labels['points'])} information points "
       f"imported -> {out_dir / 'labels.json'}" + (f"; {len(problems)} problem(s) to fix" if problems else ""))
    sys.exit(1 if problems else 0)


def cmd_analyse(s, a) -> None:
    from .evaluation.analysis import analyse
    from .evaluation.experiment import load_records

    folder = s.path("results_dir") / "main"
    records = load_records(folder)
    lab_path = Path(a.labels) if a.labels else s.path("results_dir") / "annotation" / "labels.json"
    labels = json.loads(lab_path.read_text(encoding="utf-8")) if lab_path.exists() else None
    if labels is None:
        _p(f"No labels at {lab_path}: reporting automatic measures only (RAGAS, latency).")
    meta = json.loads((folder / "run_meta.json").read_text(encoding="utf-8"))
    synthetic = bool(labels and labels.get("synthetic"))
    report = analyse(records, labels, s.path("results_dir") / "analysis", meta, synthetic)
    _p(f"Report: {report}")


def cmd_synthetic_labels(s, a) -> None:
    """Offline test helper: fills the annotation workbook with synthetic labels."""
    from .evaluation.annotation import autofill_for_testing, import_workbook
    from .evaluation.experiment import load_records

    if s["llm"].get("provider") != "demo" and not a.force:
        sys.exit("Synthetic labels are only for the offline demo profile (use --force to override).")
    out_dir = s.path("results_dir") / "annotation"
    filled = out_dir / "annotation_workbook_SYNTHETIC.xlsx"
    autofill_for_testing(out_dir / "annotation_workbook.xlsx", out_dir / "annotation_key.json", filled,
                         load_records(s.path("results_dir") / "main"))
    labels, problems = import_workbook(filled, out_dir / "annotation_key.json", out_dir / "labels.json")
    labels["synthetic"] = True
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    _p(f"SYNTHETIC labels written ({len(problems)} problems). Never report these numbers.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="harag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch", help="download the help-centre articles")
    p.add_argument("--max-articles", type=int)
    p.set_defaults(fn=cmd_fetch)
    sub.add_parser("ingest", help="build the vector index").set_defaults(fn=cmd_ingest)
    sub.add_parser("check", help="check models, Ollama and index").set_defaults(fn=cmd_check)
    p = sub.add_parser("ask", help="answer one query with both pipelines")
    p.add_argument("question")
    p.add_argument("--compare", action="store_true", help="also compute RAGAS for the baseline answer")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("queries-template", help="write the Excel query template")
    p.add_argument("--out")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_queries_template)
    p = sub.add_parser("queries-validate", help="validate the query file")
    p.add_argument("--file")
    p.add_argument("--lenient", action="store_true", help="wrong counts are warnings, not errors")
    p.set_defaults(fn=cmd_queries_validate)
    for name, fn in (("pilot", cmd_pilot), ("run", cmd_run)):
        p = sub.add_parser(name, help=f"run the {'pilot' if name == 'pilot' else 'main'} queries")
        p.add_argument("--ids", nargs="*")
        p.add_argument("--limit", type=int)
        p.add_argument("--fresh", action="store_true", help="start again (old records are moved aside)")
        p.set_defaults(fn=fn)
    p = sub.add_parser("annotation-export", help="write the blind annotation workbook")
    p.add_argument("--n", type=int)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_annotation_export)
    p = sub.add_parser("annotation-import", help="import the filled workbook")
    p.add_argument("file")
    p.set_defaults(fn=cmd_annotation_import)
    p = sub.add_parser("analyse", help="RQ1-RQ3 analysis and report")
    p.add_argument("--labels")
    p.set_defaults(fn=cmd_analyse)
    p = sub.add_parser("synthetic-labels", help="offline test only: fill the workbook with synthetic labels")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_synthetic_labels)
    a = ap.parse_args(argv)
    a.fn(load_settings(a.config), a)


if __name__ == "__main__":
    main()
