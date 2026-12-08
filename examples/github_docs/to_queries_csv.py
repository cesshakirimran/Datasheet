"""Derives queries.csv (thesis query schema) from questions_v1.jsonl for the OFFLINE EXAMPLE only.

The thesis query set for the Web of Science Help Center is written by hand (python -m harag queries-template).
This script only gives the offline profile and the tests a file with the same shape: 10 pilot + 60 main
answerable queries typed factual / procedural / multi_document, with source URLs and information points
(the reference answer split into sentences).

Run:  python examples/github_docs/to_queries_csv.py
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROCEDURAL = re.compile(r"^(how (?!long|many|much|often|soon|far|old)\w+|what (are the )?steps|what (do|should) i (need to )?do|where do i)", re.I)


def query_type(q: dict) -> str:
    if len(set(q["source_docs"])) > 1:
        return "multi_document"
    return "procedural" if PROCEDURAL.search(q["question"]) else "factual"


def points(reference: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", reference.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3] or [reference.strip()]


def main() -> None:
    urls = {r["doc_id"]: r["url"] for r in csv.DictReader((HERE / "corpus_sources.csv").open(encoding="utf-8"))}
    rows = [json.loads(line) for line in (HERE / "questions_v1.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rows = [r for r in rows if r["answerable"]]
    for r in rows:
        r["qt"] = query_type(r)
    rng = random.Random(42)
    rng.shuffle(rows)
    by_type = {t: [r for r in rows if r["qt"] == t] for t in ("factual", "procedural", "multi_document")}
    pilot = by_type["factual"][:4] + by_type["procedural"][:4] + by_type["multi_document"][:2]
    rest = [r for r in rows if r not in pilot]
    rest_by = {t: [r for r in rest if r["qt"] == t] for t in by_type}
    want = {"multi_document": min(8, len(rest_by["multi_document"])), "procedural": min(20, len(rest_by["procedural"]))}
    want["factual"] = 60 - want["multi_document"] - want["procedural"]
    main_q = [r for t, n in want.items() for r in rest_by[t][:n]]
    assert len(pilot) == 10 and len(main_q) == 60, (len(pilot), len(main_q))
    out = HERE / "queries.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "split", "query_type", "query", "reference_answer", "source_urls",
                    "information_points", "notes"])
        for split, prefix, items in (("pilot", "P", pilot), ("main", "Q", main_q)):
            for i, r in enumerate(sorted(items, key=lambda r: r["id"]), start=1):
                w.writerow([f"{prefix}{i:02d}", split, r["qt"], r["question"], r["reference"],
                            "\n".join(urls[d] for d in r["source_docs"]), "\n".join(points(r["reference"])),
                            f"example, from {r['id']}"])
    print(f"wrote {out}: 10 pilot + 60 main")


if __name__ == "__main__":
    main()
