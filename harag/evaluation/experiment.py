"""Run the pilot or the main experiment: every query through both pipelines, one record per query.

Records are appended to results/<split>/records.jsonl as they finish, so an interrupted run resumes where it
stopped. Queries are processed sequentially (Section 4.3.1). If the configuration or the query file changes, the
old records are moved aside instead of being mixed with new ones.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from ..config import Settings
from ..pipeline import HallucinationAwareRAG
from ..queries import load_queries, select


def environment() -> dict:
    env = {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
           "processor": platform.processor(), "python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        import psutil  # optional

        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            env["gpu"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    for mod in ("chromadb", "sentence_transformers", "ragas", "langchain_ollama", "transformers", "torch"):
        try:
            env.setdefault("packages", {})[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            continue
    return env


def fingerprint(settings: Settings, rag: HallucinationAwareRAG, query_file: Path) -> dict:
    keys = ("llm", "embeddings", "vector_store", "retrieval", "chunking", "verification", "confidence", "ragas")
    fp = {k: settings.get(k) for k in keys}
    fp["system"] = rag.describe()
    fp["queries_sha"] = hashlib.sha1(Path(query_file).read_bytes()).hexdigest()[:12]
    index_meta = settings.path("index_dir") / "meta.json"
    fp["index"] = json.loads(index_meta.read_text()) if index_meta.exists() else None
    return json.loads(json.dumps(fp, default=str))


def run_split(settings: Settings, split: str, ids: list[str] | None = None, limit: int | None = None,
              fresh: bool = False, log=print) -> Path:
    qfile = settings.path("queries_file")
    queries = select(load_queries(qfile), split, ids, limit)
    if not queries:
        raise SystemExit(f"No {split} queries in {qfile}")
    rag = HallucinationAwareRAG(settings)
    out_dir = settings.path("results_dir") / split
    fp = fingerprint(settings, rag, qfile)
    meta_path, rec_path = out_dir / "run_meta.json", out_dir / "records.jsonl"
    if out_dir.exists() and meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if fresh or old.get("fingerprint") != fp:
            backup = out_dir.with_name(f"{split}_old_{time.strftime('%Y%m%d-%H%M%S')}")
            shutil.move(str(out_dir), backup)
            log(f"  {'--fresh' if fresh else 'settings or queries changed'}: previous run moved to {backup}")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if rec_path.exists():
        done = {json.loads(line)["query_id"] for line in rec_path.read_text(encoding="utf-8").splitlines() if line}
    meta = {"split": split, "fingerprint": fp, "environment": environment(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_queries": len(queries)}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    todo = [q for q in queries if q["query_id"] not in done]
    log(f"{split}: {len(queries)} queries, {len(done)} already done, {len(todo)} to run  "
        f"[{rag.llm.describe().get('model')}, RAGAS {rag.ragas.name}]")
    t_start = time.perf_counter()
    with rec_path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(todo, start=1):
            t0 = time.perf_counter()
            rec = rag.run(q["query"], query_id=q["query_id"], evaluate_baseline=True)
            rec.update(query_type=q["query_type"], split=split)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            ha = rec["hallucination_aware"]
            c = ha["confidence"]["C"]
            log(f"  [{i}/{len(todo)}] {q['query_id']} {q['query_type']:<14} "
                f"claims={ha['initial_verification']['n_claims']} halluc={ha['initial_verification']['n_hallucinated']} "
                f"repaired={'yes' if ha['repair_attempted'] else 'no '} C={'n/a' if c is None else f'{c:.2f}'} "
                f"({time.perf_counter() - t0:.1f}s)")
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["run_seconds_this_session"] = round(time.perf_counter() - t_start, 1)
    meta["llm_by_task"] = {k: v.__dict__ for k, v in rag.llm.by_task.items()}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_records(folder: Path) -> list[dict]:
    path = Path(folder) / "records.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No records in {folder}. Run the experiment first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ pilot feasibility report

def _q(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"mean {statistics.mean(values):.1f}, median {statistics.median(values):.1f}, max {max(values):.1f}"


def pilot_report(settings: Settings, folder: Path) -> Path:
    records = load_records(folder)
    meta = json.loads((folder / "run_meta.json").read_text(encoding="utf-8"))
    llm_cfg = settings["llm"]
    limits, num_ctx = llm_cfg.get("max_tokens", {}) or {}, int(llm_cfg.get("num_ctx", 4096))
    by_task = meta.get("llm_by_task", {})
    n = len(records)
    ha = [r["hallucination_aware"] for r in records]
    ragas_fail = {"HA F": sum(h["ragas"]["F"] is None for h in ha), "HA AR": sum(h["ragas"]["AR"] is None for h in ha),
                  "Baseline F": sum(r["baseline"].get("ragas", {}).get("F") is None for r in records),
                  "Baseline AR": sum(r["baseline"].get("ragas", {}).get("AR") is None for r in records)}
    parse_fail = sum(h["initial_verification"]["parse_failed"] for h in ha)
    repaired = [h for h in ha if h["repair_attempted"]]
    post = [h["post_repair_verification"] for h in repaired if h.get("post_repair_verification")]
    still = sum(1 for p in post if p["detected"])
    gen_tokens = [r["usage"].get("generation", {}).get("completion_tokens", 0) for r in records]
    gen_limit = int(limits.get("generate", 400))
    hit_limit = sum(t >= gen_limit for t in gen_tokens)
    lines = [f"# Pilot feasibility report ({n} queries)", "",
             f"Model: {llm_cfg.get('model')} via {llm_cfg.get('provider')}, num_ctx {num_ctx}, "
             f"RAGAS back-end: {settings.get('ragas', {}).get('backend')}", "",
             "## Checks", "",
             "| Check | Result | What to do if it fails |", "|---|---|---|",
             f"| Claim-verification JSON parsed | {n - parse_fail}/{n} | improve prompt or switch to llm `format: json` |",
             f"| Answers stopped at the {gen_limit}-token limit | {hit_limit}/{n} | raise `max_tokens.generate` |",
             f"| RAGAS scores computed (HA F / AR) | {n - ragas_fail['HA F']}/{n}, {n - ragas_fail['HA AR']}/{n} | "
             "if failures: `ragas.backend: builtin` (same metric definitions) |",
             f"| RAGAS scores computed (baseline F / AR) | {n - ragas_fail['Baseline F']}/{n}, "
             f"{n - ragas_fail['Baseline AR']}/{n} | as above |",
             f"| Repairs attempted | {len(repaired)}/{n} | - |",
             f"| Post-repair verification still finds hallucinations | {still}/{len(post)} | "
             "decide whether to keep the post-repair verification pass (Section 4.4.2) |", "",
             "## Context window (prompt tokens + output limit vs num_ctx)", "",
             "| LLM task | calls | max prompt tokens | output limit | prompts at risk of truncation | JSON failures |",
             "|---|---|---|---|---|---|"]
    for task, s in sorted(by_task.items()):
        lim = limits.get(task, limits.get("default", 512))
        lines.append(f"| {task} | {s['calls']} | {s['max_prompt_tokens']} | {lim} | {s['context_warnings']} | "
                     f"{s['json_failures']} |")
    lat_b = [r["latency"]["baseline_s"] for r in records]
    lat_h = [r["latency"]["hallucination_aware_s"] for r in records]
    lines += ["", "## Latency per query (seconds)", "",
              f"- Baseline: {_q(lat_b)}", f"- Hallucination-aware: {_q(lat_h)}",
              f"- Estimated time for 60 main queries (both pipelines + baseline RAGAS): "
              f"{sum(sum(r['timings'].values()) for r in records) / max(n, 1) * 60 / 60:.0f} minutes", "",
              "Cached LLM responses are counted with the latency measured when they were first computed.", "",
              "## Per query", "", "| query | type | claims | hallucinated | repaired | post-repair hallucinated | C |",
              "|---|---|---|---|---|---|---|"]
    for r, h in zip(records, ha):
        p = h.get("post_repair_verification")
        c = h["confidence"]["C"]
        lines.append(f"| {r['query_id']} | {r.get('query_type', '')} | {h['initial_verification']['n_claims']} | "
                     f"{h['initial_verification']['n_hallucinated']} | {'yes' if h['repair_attempted'] else 'no'} | "
                     f"{'' if not p else p['n_hallucinated']} | {'n/a' if c is None else f'{c:.2f}'} |")
    lines += ["", "Pilot queries are used only to check the setup; they are not part of the main evaluation."]
    out = folder / "pilot_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
