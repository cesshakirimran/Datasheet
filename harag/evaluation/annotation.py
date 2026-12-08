"""Manual annotation (Section 4.6): Excel workbook export and import.

Sample: 30 of the 60 main queries, stratified random by query type (proportional allocation, fixed seed).
Each sampled query gives two response records (baseline final response, hallucination-aware final response),
so 60 response records. Records are shuffled and given opaque IDs (R01..R60), and the workbook contains no
verification labels, confidence scores or pipeline names, so annotation is blind. The key that maps IDs back is
written to a separate JSON file - keep it closed while annotating.

Sheets
  Instructions  how to label
  Responses     one row per response record: query, retrieved context, response, reference answer -> correct (1/0)
  Claims        one row per claim of each response -> supported / unsupported / contradicted vs the RETRIEVED context
  Coverage      one row per (response record, required information point) -> covered (1/0)

Claims are the ones the system extracted from each response, with unique claim IDs; the annotator labels them
without seeing the system's labels. If a response contains a factual statement missing from its claim list, the
annotator writes it in the `missing_claims` column of the Responses sheet (reported as a limitation of RQ1).
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from ..queries import QUERY_TYPES, load_queries

CLAIM_LABELS = ("supported", "unsupported", "contradicted")

INSTRUCTIONS = """Annotation instructions (single annotator, blind)

You label 60 response records. Each one is the answer of a help-centre assistant to a user query. You do not know
which system produced a response; do not try to find out, and do not open the key file before you have finished.

1. Responses sheet - read the query, the retrieved context (Contexts sheet, same context_id) and the response.
   correct: 1 if the response correctly answers the query according to the reference answer and source articles
   (no wrong information that matters, nothing essential missing), otherwise 0. A response saying the
   information was not found is 0 when the reference answer exists.
   missing_claims: optional - factual statements in the response that are missing from its claim list.
2. Claims sheet - label each claim against the RETRIEVED CONTEXT only (not your own knowledge, not the reference):
   supported     the context provides sufficient evidence for the claim
   unsupported   the context does not provide enough evidence to support or contradict it
   contradicted  the claim conflicts with the context
3. Coverage sheet - for each required information point: covered = 1 if the response contains it (same meaning,
   any wording), otherwise 0.

Use the dropdowns. Leave notes in the notes columns. Save the file and run:
   python -m harag annotation-import <this file>
"""


def stratified_sample(queries: list[dict], n: int, seed: int) -> list[dict]:
    """Proportional allocation across query types (largest remainder), random within each type."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for q in queries:
        groups[q["query_type"]].append(q)
    total = len(queries)
    if n >= total:
        return list(queries)
    exact = {t: n * len(g) / total for t, g in groups.items()}
    alloc = {t: int(v) for t, v in exact.items()}
    for t in sorted(exact, key=lambda t: (-(exact[t] - alloc[t]), t))[: n - sum(alloc.values())]:
        alloc[t] += 1
    chosen = []
    for t in sorted(groups):
        chosen.extend(rng.sample(sorted(groups[t], key=lambda q: q["query_id"]), alloc[t]))
    return sorted(chosen, key=lambda q: q["query_id"])


def _claims_of(record: dict, pipeline: str) -> list[dict]:
    """Claims the system extracted from the final response of a pipeline, with the system labels (kept in the key)."""
    ha = record["hallucination_aware"]
    if pipeline == "baseline" or not ha["repair_attempted"]:
        return ha["initial_verification"]["claims"]
    post = ha.get("post_repair_verification")
    return post["claims"] if post else []


def export_workbook(records: list[dict], queries_file: Path, out_dir: Path, n_queries: int = 30,
                    seed: int = 42) -> tuple[Path, Path]:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    queries = {q["query_id"]: q for q in load_queries(queries_file)}
    by_id = {r["query_id"]: r for r in records}
    pool = [queries[qid] for qid in by_id if qid in queries]
    sample = stratified_sample(pool, n_queries, seed)
    for q in sample:
        ha = by_id[q["query_id"]]["hallucination_aware"]
        if ha["repair_attempted"] and not ha.get("post_repair_verification"):
            raise SystemExit("Repaired responses have no claim list (post-repair verification was off). "
                             "Run the experiment with verification.post_repair_verification: true.")

    items = [(q, p) for q in sample for p in ("baseline", "hallucination_aware")]
    random.Random(seed + 1).shuffle(items)
    context_ids = {q["query_id"]: f"X{i:02d}" for i, q in enumerate(random.Random(seed + 2).sample(sample, len(sample)), 1)}

    wb = Workbook()
    head_font, head_fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E79")
    wrap = Alignment(wrap_text=True, vertical="top")

    def sheet(title, header, widths):
        ws = wb.create_sheet(title)
        ws.append(header)
        for c in ws[1]:
            c.font, c.fill = head_font, head_fill
        for col, w in zip("ABCDEFGHIJ", widths):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "A2"
        return ws

    info = wb.active
    info.title = "Instructions"
    info.column_dimensions["A"].width = 120
    for line in INSTRUCTIONS.splitlines():
        info.append([line])

    ctx = sheet("Contexts", ["context_id", "passage", "article", "url", "text"], [10, 8, 35, 45, 110])
    for q in sorted(sample, key=lambda q: context_ids[q["query_id"]]):
        for i, h in enumerate(by_id[q["query_id"]]["retrieved"], start=1):
            ctx.append([context_ids[q["query_id"]], i, h["title"], h["url"], h["text"]])

    resp = sheet("Responses", ["record_id", "context_id", "query", "response", "reference_answer", "source_urls",
                               "correct", "missing_claims", "notes"], [10, 10, 40, 70, 60, 40, 9, 35, 30])
    claims_ws = sheet("Claims", ["claim_id", "record_id", "claim", "label", "notes"], [12, 10, 90, 15, 35])
    cov = sheet("Coverage", ["point_id", "record_id", "information_point", "covered", "notes"], [12, 10, 80, 10, 30])

    key = {"seed": seed, "n_queries": len(sample), "sampled_query_ids": [q["query_id"] for q in sample],
           "by_type": dict(collections.Counter(q["query_type"] for q in sample)), "records": {}, "claims": {},
           "points": {}}
    for i, (q, pipeline) in enumerate(items, start=1):
        rid = f"R{i:02d}"
        rec = by_id[q["query_id"]]
        answer = rec["baseline"]["final_answer"] if pipeline == "baseline" else rec[pipeline]["final_answer"]
        resp.append([rid, context_ids[q["query_id"]], q["query"], answer, q["reference_answer"],
                     "\n".join(q["source_urls"]), None, None, None])
        key["records"][rid] = {"query_id": q["query_id"], "pipeline": pipeline, "query_type": q["query_type"]}
        for j, c in enumerate(_claims_of(rec, pipeline), start=1):
            cid = f"{rid}-C{j}"
            claims_ws.append([cid, rid, c["claim"], None, None])
            key["claims"][cid] = {"record_id": rid, "system_claim_id": c["claim_id"], "system_label": c["label"]}
        for j, p in enumerate(q["information_points"], start=1):
            pid = f"{rid}-P{j}"
            cov.append([pid, rid, p, None, None])
            key["points"][pid] = {"record_id": rid, "point": j}

    dvs = {"Responses": ("G", '"1,0"'), "Claims": ("D", f'"{",".join(CLAIM_LABELS)}"'), "Coverage": ("D", '"1,0"')}
    for name, (col, formula) in dvs.items():
        ws = wb[name]
        dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{ws.max_row}")
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = wrap

    out_dir.mkdir(parents=True, exist_ok=True)
    wb_path, key_path = out_dir / "annotation_workbook.xlsx", out_dir / "annotation_key.json"
    wb.save(wb_path)
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    return wb_path, key_path


def import_workbook(path: Path, key_path: Path, out_path: Path) -> tuple[dict, list[str]]:
    """Reads the filled workbook, checks completeness and writes the labels joined with the key."""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))

    def rows(name):
        it = wb[name].iter_rows(values_only=True)
        header = [str(h) for h in next(it)]
        return [dict(zip(header, r)) for r in it if r and r[0]]

    problems = []
    labels = {"records": {}, "claims": {}, "points": {}}
    for r in rows("Responses"):
        rid = str(r["record_id"])
        v = r.get("correct")
        if v in (None, ""):
            problems.append(f"Responses {rid}: 'correct' is empty")
            continue
        try:
            v = int(float(v))
            assert v in (0, 1)
        except (ValueError, AssertionError):
            problems.append(f"Responses {rid}: 'correct' must be 1 or 0, not {r.get('correct')!r}")
            continue
        labels["records"][rid] = {**key["records"][rid], "correct": v, "missing_claims": r.get("missing_claims") or "",
                                  "notes": r.get("notes") or ""}
    for r in rows("Claims"):
        cid = str(r["claim_id"])
        v = str(r.get("label") or "").strip().lower()
        if v not in CLAIM_LABELS:
            problems.append(f"Claims {cid}: label must be one of {', '.join(CLAIM_LABELS)}, not {r.get('label')!r}")
            continue
        labels["claims"][cid] = {**key["claims"][cid], "human_label": v, "claim": r.get("claim")}
    for r in rows("Coverage"):
        pid = str(r["point_id"])
        v = r.get("covered")
        try:
            v = int(float(v))
            assert v in (0, 1)
        except (TypeError, ValueError, AssertionError):
            problems.append(f"Coverage {pid}: 'covered' must be 1 or 0, not {r.get('covered')!r}")
            continue
        labels["points"][pid] = {**key["points"][pid], "covered": v}
    for part in ("records", "claims", "points"):
        missing = set(key[part]) - set(labels[part])
        problems += [f"{part}: {m} has no label" for m in sorted(missing) if not any(m in p for p in problems)]
    labels["key"] = {k: key[k] for k in ("seed", "n_queries", "sampled_query_ids", "by_type")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    return labels, problems


def autofill_for_testing(wb_path: Path, key_path: Path, out_path: Path, records: list[dict], seed: int = 7) -> None:
    """Fills a workbook with SYNTHETIC labels (offline tests only, never for the thesis): claim labels copy the
    system labels with 15 % flipped; correctness and coverage follow the labels with noise."""
    from openpyxl import load_workbook

    rng = random.Random(seed)
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    wb = load_workbook(wb_path)
    bad = collections.Counter()
    for row in wb["Claims"].iter_rows(min_row=2):
        k = key["claims"][row[0].value]
        lab = k["system_label"] if rng.random() > 0.15 else rng.choice(CLAIM_LABELS)
        row[3].value = lab
        bad[k["record_id"]] += lab != "supported"
    for row in wb["Responses"].iter_rows(min_row=2):
        rid = row[0].value
        row[6].value = int((bad[rid] == 0) if rng.random() > 0.15 else rng.random() < 0.5)
    for row in wb["Coverage"].iter_rows(min_row=2):
        rid = row[0].value.split("-")[0]
        row[3].value = int(rng.random() < (0.85 if bad[rid] == 0 else 0.5))
    wb.save(out_path)


__all__ = ["export_workbook", "import_workbook", "stratified_sample", "QUERY_TYPES"]
