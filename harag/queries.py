"""Evaluation query set (Section 4.6): 10 pilot queries + 60 main queries, prepared manually.

Each query has: query_id, split (pilot | main), query_type (factual | procedural | multi_document), the query text,
a reference answer written from the official help-centre articles, the source article URL(s) and the required
information points (used for answer coverage, AC = K_c / K_t).

Files: an Excel workbook made by `python -m harag queries-template` (sheet "Queries"), or a CSV with the same
columns. Multiple URLs or information points go in one cell, one per line (or separated by " | ").
"""
from __future__ import annotations

import collections
import csv
import json
import re
from pathlib import Path

COLUMNS = ["query_id", "split", "query_type", "query", "reference_answer", "source_urls", "information_points",
           "notes"]
QUERY_TYPES = ("factual", "procedural", "multi_document")
SPLITS = ("pilot", "main")
EXPECTED = {"pilot": 10, "main": 60}

INSTRUCTIONS = [
    "Evaluation query set: one row per query on the 'Queries' sheet.",
    "",
    "query_id: unique, e.g. P01..P10 for the pilot and Q01..Q60 for the main set.",
    "split: pilot (10 queries, used only to test the setup) or main (60 queries, the experiment). "
    "Pilot and main queries must be different.",
    "query_type: factual (one fact from one article), procedural (steps of a task), or multi_document "
    "(the answer needs information from two or more articles).",
    "query: written as a Help Center user would ask it.",
    "reference_answer: written by you from the official article(s) only.",
    "source_urls: the help-centre article URL(s) the reference answer comes from, one per line.",
    "information_points: the pieces of information a complete answer must contain, one per line. "
    "These are scored covered / not covered during annotation (answer coverage).",
    "notes: optional.",
    "",
    "Check the file with:  python -m harag queries-validate",
]


def _split_multi(value) -> list[str]:
    if value is None:
        return []
    parts = re.split(r"\r?\n|\s\|\s", str(value))
    return [re.sub(r"^\s*(?:\d+[.)]|[-•*])\s*", "", p).strip() for p in parts if p.strip()]


def load_queries(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        ws = load_workbook(path, read_only=True, data_only=True)["Queries"]
        rows = list(ws.iter_rows(values_only=True))
        header = [str(h).strip() if h else "" for h in rows[0]]
        raw = [dict(zip(header, r)) for r in rows[1:] if any(v not in (None, "") for v in r)]
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            raw = list(csv.DictReader(f))
    elif path.suffix.lower() == ".jsonl":
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        raise ValueError(f"Unsupported query file: {path}")
    out = []
    for r in raw:
        q = {k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS}
        for k in ("query_id", "split", "query_type", "query", "reference_answer", "notes"):
            q[k] = str(q[k]).strip()
        q["split"], q["query_type"] = q["split"].lower(), q["query_type"].lower().replace("-", "_").replace(" ", "_")
        q["source_urls"] = r["source_urls"] if isinstance(r.get("source_urls"), list) else _split_multi(r.get("source_urls"))
        q["information_points"] = (r["information_points"] if isinstance(r.get("information_points"), list)
                                   else _split_multi(r.get("information_points")))
        out.append(q)
    return out


def validate_queries(queries: list[dict], base_url: str = "", strict_counts: bool = True) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings)."""
    errors, warnings = [], []
    ids = collections.Counter(q["query_id"] for q in queries)
    for qid, n in ids.items():
        if not qid:
            errors.append("a row has no query_id")
        elif n > 1:
            errors.append(f"{qid}: query_id used {n} times")
    texts = collections.defaultdict(list)
    for q in queries:
        qid = q["query_id"] or "(no id)"
        texts[re.sub(r"\W+", " ", q["query"].lower()).strip()].append(qid)
        if q["split"] not in SPLITS:
            errors.append(f"{qid}: split must be pilot or main, not '{q['split']}'")
        if q["query_type"] not in QUERY_TYPES:
            errors.append(f"{qid}: query_type must be one of {', '.join(QUERY_TYPES)}, not '{q['query_type']}'")
        for k in ("query", "reference_answer"):
            if not q[k]:
                errors.append(f"{qid}: {k} is empty")
        if not q["source_urls"]:
            errors.append(f"{qid}: no source_urls")
        for u in q["source_urls"]:
            if not u.startswith("http"):
                errors.append(f"{qid}: source URL is not a URL: {u}")
            elif base_url and not u.startswith(base_url.rstrip("/")):
                warnings.append(f"{qid}: source URL outside the help centre ({base_url}): {u}")
        if not q["information_points"]:
            errors.append(f"{qid}: no information_points")
        if q["query_type"] == "multi_document" and len(set(q["source_urls"])) < 2:
            warnings.append(f"{qid}: multi_document query with fewer than two source articles")
    for t, qids in texts.items():
        if t and len(qids) > 1:
            errors.append(f"same query text in {', '.join(qids)}")
    by_split = collections.Counter(q["split"] for q in queries)
    for split, n in EXPECTED.items():
        if by_split.get(split, 0) != n:
            (errors if strict_counts else warnings).append(f"{split}: {by_split.get(split, 0)} queries, expected {n}")
    for split in SPLITS:
        types = collections.Counter(q["query_type"] for q in queries if q["split"] == split)
        missing = [t for t in QUERY_TYPES if not types.get(t)]
        if by_split.get(split) and missing:
            warnings.append(f"{split}: no queries of type {', '.join(missing)}")
    return errors, warnings


def summary(queries: list[dict]) -> dict:
    out = {}
    for split in SPLITS:
        qs = [q for q in queries if q["split"] == split]
        out[split] = {"n": len(qs), "by_type": dict(collections.Counter(q["query_type"] for q in qs)),
                      "information_points": sum(len(q["information_points"]) for q in qs)}
    return out


def write_template(path: Path, examples: list[dict] | None = None) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Queries"
    ws.append(COLUMNS)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
    widths = {"A": 10, "B": 8, "C": 15, "D": 45, "E": 60, "F": 50, "G": 60, "H": 25}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    rows = examples or ([{"query_id": f"P{i:02d}", "split": "pilot"} for i in range(1, 11)]
                        + [{"query_id": f"Q{i:02d}", "split": "main"} for i in range(1, 61)])
    for r in rows:
        ws.append([("\n".join(r.get(k)) if isinstance(r.get(k), list) else r.get(k, "")) for k in COLUMNS])
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    n = ws.max_row + 50
    dv_split = DataValidation(type="list", formula1='"pilot,main"', allow_blank=True)
    dv_type = DataValidation(type="list", formula1=f'"{",".join(QUERY_TYPES)}"', allow_blank=True)
    ws.add_data_validation(dv_split)
    ws.add_data_validation(dv_type)
    dv_split.add(f"B2:B{n}")
    dv_type.add(f"C2:C{n}")
    ws.freeze_panes = "A2"
    info = wb.create_sheet("Instructions")
    info.column_dimensions["A"].width = 120
    for line in INSTRUCTIONS:
        info.append([line])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def select(queries: list[dict], split: str, ids: list[str] | None = None, limit: int | None = None) -> list[dict]:
    qs = [q for q in queries if q["split"] == split]
    if ids:
        wanted = set(ids)
        qs = [q for q in qs if q["query_id"] in wanted]
    return qs[:limit] if limit else qs
