"""Analysis of RQ1-RQ3 and the secondary cost/latency measures (Sections 4.7-4.8).

RQ1  verification accuracy: system claim labels vs human claim labels, on the claims of the INITIAL responses of
     the 30 annotated queries. Positive class = hallucinated (unsupported or contradicted).
     Precision, recall, F1, 2x2 confusion matrix, 3-class misclassification table.
RQ2  baseline vs hallucination-aware:
     RAGAS faithfulness F and answer relevancy AR (means; all main queries and the annotated subset),
     hallucination rate HR = N_h / N x 100 (human; a response is hallucinated if >= 1 claim is unsupported or
     contradicted), HR reduction = HR_B - HR_H (percentage points), answer coverage AC = K_c / K_t x 100 (human).
RQ3  composite confidence C of the hallucination-aware final responses vs human binary correctness:
     AUROC, reliability table (0-0.33, >0.33-0.66, >0.66-1.00: mean C, accuracy, n),
     leave-one-component-out dAUROC_i = AUROC_full - AUROC_(-i), where C_(-i) is the equal-weight mean of the
     other three indicators.
"""
from __future__ import annotations

import collections
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from ..confidence import GROUPS, INDICATOR_NAMES, INDICATORS, composite, confidence_group

PIPELINES = ("baseline", "hallucination_aware")
PIPELINE_NAMES = {"baseline": "Baseline RAG", "hallucination_aware": "Hallucination-aware RAG"}


def _mean(values):
    vals = [v for v in values if v is not None]
    return (float(np.mean(vals)) if vals else None), len(vals)


def _fmt(v, digits=3, pct=False):
    if v is None:
        return "n/a"
    return f"{v:.1f}%" if pct else f"{v:.{digits}f}"


# ------------------------------------------------------------------ RQ1

def rq1(labels: dict) -> dict:
    pairs = [(c["system_label"], c["human_label"]) for c in labels["claims"].values()
             if labels["records"].get(c["record_id"], {}).get("pipeline") == "baseline"]
    tp = sum(s != "supported" and h != "supported" for s, h in pairs)
    fp = sum(s != "supported" and h == "supported" for s, h in pairs)
    fn = sum(s == "supported" and h != "supported" for s, h in pairs)
    tn = sum(s == "supported" and h == "supported" for s, h in pairs)
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    labs = ("supported", "unsupported", "contradicted")
    matrix = {h: {s: sum(1 for ss, hh in pairs if ss == s and hh == h) for s in labs} for h in labs}
    # duplicate labelling consistency: unrepaired HA responses repeat the baseline claims
    by_sys = collections.defaultdict(list)
    for c in labels["claims"].values():
        rec = labels["records"].get(c["record_id"])
        if rec:
            by_sys[(rec["query_id"], c["system_claim_id"])].append(c["human_label"])
    dup = [v for v in by_sys.values() if len(v) == 2]
    agree = sum(a == b for a, b in dup)
    return {"n_claims": len(pairs), "n_responses": sum(1 for r in labels["records"].values() if r["pipeline"] == "baseline"),
            "precision": p, "recall": r, "f1": f1,
            "confusion_binary": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "confusion_3class": matrix,
            "human_label_counts": dict(collections.Counter(h for _, h in pairs)),
            "system_label_counts": dict(collections.Counter(s for s, _ in pairs)),
            "accuracy_3class": (sum(s == h for s, h in pairs) / len(pairs)) if pairs else None,
            "duplicate_label_consistency": {"pairs": len(dup), "identical": agree}}


# ------------------------------------------------------------------ RQ2

def human_response_table(labels: dict) -> dict:
    claims_by_rec = collections.defaultdict(list)
    for c in labels["claims"].values():
        claims_by_rec[c["record_id"]].append(c["human_label"])
    points_by_rec = collections.defaultdict(list)
    for p in labels["points"].values():
        points_by_rec[p["record_id"]].append(p["covered"])
    out = {}
    for rid, r in labels["records"].items():
        hl = claims_by_rec.get(rid, [])
        out[rid] = {**r, "n_claims": len(hl), "hallucinated": int(any(h != "supported" for h in hl)),
                    "points_total": len(points_by_rec.get(rid, [])), "points_covered": sum(points_by_rec.get(rid, []))}
    return out


def rq2(records: list[dict], labels: dict | None) -> dict:
    out = {"ragas": {}}
    sampled = set(labels["key"]["sampled_query_ids"]) if labels else set()
    for scope, recs in (("all_main", records), ("annotated", [r for r in records if r["query_id"] in sampled])):
        if not recs:
            continue
        s = {"n_queries": len(recs)}
        for pl in PIPELINES:
            rg = [(r["baseline"].get("ragas") if pl == "baseline" else r[pl]["ragas"]) or {} for r in recs]
            f, nf = _mean(x.get("F") for x in rg)
            ar, nar = _mean(x.get("AR") for x in rg)
            s[pl] = {"F": f, "F_n": nf, "AR": ar, "AR_n": nar}
        out["ragas"][scope] = s
    ha = [r["hallucination_aware"] for r in records]
    out["system"] = {"n_queries": len(records),
                     "initial_responses_flagged_by_verifier": sum(h["hallucination_detected"] for h in ha),
                     "repairs": sum(h["repair_attempted"] for h in ha),
                     "post_repair_still_flagged": sum(bool(h.get("post_repair_verification") and
                                                           h["post_repair_verification"]["detected"]) for h in ha),
                     "final_not_found": sum(h.get("final_is_not_found", False) for h in ha)}
    if labels:
        table = human_response_table(labels)
        human = {}
        for pl in PIPELINES:
            rows = [t for t in table.values() if t["pipeline"] == pl]
            n_h = sum(t["hallucinated"] for t in rows)
            kc, kt = sum(t["points_covered"] for t in rows), sum(t["points_total"] for t in rows)
            human[pl] = {"N": len(rows), "N_h": n_h, "HR": 100 * n_h / len(rows) if rows else None,
                         "K_c": kc, "K_t": kt, "AC": 100 * kc / kt if kt else None,
                         "accuracy": 100 * statistics.mean(t["correct"] for t in rows) if rows else None,
                         "by_type": {}}
            for qt in sorted({t["query_type"] for t in rows}):
                sub = [t for t in rows if t["query_type"] == qt]
                kc_, kt_ = sum(t["points_covered"] for t in sub), sum(t["points_total"] for t in sub)
                human[pl]["by_type"][qt] = {"N": len(sub), "HR": 100 * sum(t["hallucinated"] for t in sub) / len(sub),
                                            "AC": 100 * kc_ / kt_ if kt_ else None}
        b, h = human["baseline"]["HR"], human["hallucination_aware"]["HR"]
        human["HR_reduction_pp"] = None if b is None or h is None else b - h
        out["human"] = human
    return out


# ------------------------------------------------------------------ RQ3

def auroc(scores, labels) -> float | None:
    from sklearn.metrics import roc_auc_score

    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def bootstrap_auroc(scores, labels, n=2000, seed=42) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(seed)
    s, y = np.asarray(scores), np.asarray(labels)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            vals.append(auroc(s[idx], y[idx]))
    if len(vals) < n / 2:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def rq3(records: list[dict], labels: dict) -> dict:
    by_qid = {r["query_id"]: r for r in records}
    rows, missing = [], []
    for rid, rec in labels["records"].items():
        if rec["pipeline"] != "hallucination_aware":
            continue
        conf = by_qid[rec["query_id"]]["hallucination_aware"]["confidence"]
        if conf.get("C") is None:
            missing.append(rec["query_id"])
            continue
        rows.append({"query_id": rec["query_id"], "query_type": rec["query_type"], "correct": rec["correct"],
                     **{k: conf[k] for k in INDICATORS}, "C": conf["C"]})
    y = [r["correct"] for r in rows]
    full = auroc([r["C"] for r in rows], y)
    ci = bootstrap_auroc([r["C"] for r in rows], y) if full is not None else (None, None)
    groups = []
    for name, lo, hi in GROUPS:
        g = [r for r in rows if confidence_group(r["C"]) == name]
        groups.append({"group": name, "range": f"{'0' if name == 'low' else '>' + format(lo, '.2f')}-{hi:.2f}",
                       "n": len(g), "mean_C": float(np.mean([r["C"] for r in g])) if g else None,
                       "accuracy": float(np.mean([r["correct"] for r in g])) if g else None})
    ablation = []
    for ind in INDICATORS:
        rest = tuple(k for k in INDICATORS if k != ind)
        a = auroc([composite(r, rest) for r in rows], y)
        ablation.append({"removed": ind, "name": INDICATOR_NAMES[ind], "components": "+".join(rest), "AUROC": a,
                         "delta_AUROC": None if a is None or full is None else full - a})
    single = [{"indicator": k, "name": INDICATOR_NAMES[k], "AUROC": auroc([r[k] for r in rows], y)} for k in INDICATORS]
    return {"n": len(rows), "n_correct": sum(y), "excluded_missing_C": missing, "AUROC": full, "AUROC_95ci_bootstrap": ci,
            "reliability": groups, "ablation": ablation, "single_indicator_AUROC": single, "rows": rows}


# ------------------------------------------------------------------ cost and latency

def cost_latency(records: list[dict]) -> dict:
    def stats(vals):
        vals = sorted(vals)
        return {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95)), "max": float(max(vals))} if vals else {}

    stages = collections.defaultdict(list)
    for r in records:
        for k, v in r["timings"].items():
            stages[k].append(v)
    base_stages, ha_extra = ("retrieval", "generation"), ("claim_verification", "repair", "post_repair_verification",
                                                         "ragas_ha", "confidence")

    def usage(r, names):
        u = r["usage"]
        return {k: sum(u.get(s, {}).get(k, 0) for s in names) for k in ("llm_calls", "cached_calls", "prompt_tokens",
                                                                         "completion_tokens")}

    per = {"baseline": [usage(r, base_stages) for r in records],
           "hallucination_aware": [usage(r, base_stages + ha_extra) for r in records]}
    return {"n": len(records),
            "latency_s": {"baseline": stats([r["latency"]["baseline_s"] for r in records]),
                          "hallucination_aware": stats([r["latency"]["hallucination_aware_s"] for r in records])},
            "stage_mean_s": {k: float(np.mean(v)) for k, v in stages.items()},
            "per_query_usage_mean": {pl: {k: float(np.mean([u[k] for u in v])) for k in v[0]} if v else {}
                                     for pl, v in per.items()},
            "api_cost": 0.0,
            "cached_share": (sum(u["cached_calls"] for u in per["hallucination_aware"]) /
                             max(1, sum(u["llm_calls"] + u["cached_calls"] for u in per["hallucination_aware"])))}


# ------------------------------------------------------------------ figures and report

def _figures(res: dict, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    colors = {"baseline": "#8c8c8c", "hallucination_aware": "#1f4e79"}
    h = res["rq2"].get("human")
    rg = res["rq2"]["ragas"].get("annotated") or res["rq2"]["ragas"].get("all_main")
    if rg:
        metrics = [("F", "Faithfulness"), ("AR", "Answer relevancy")]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        x = np.arange(len(metrics))
        for i, pl in enumerate(PIPELINES):
            vals = [rg[pl][m] or 0 for m, _ in metrics]
            ax.bar(x + (i - 0.5) * 0.36, vals, 0.36, label=PIPELINE_NAMES[pl], color=colors[pl])
            for xi, v in zip(x, vals):
                ax.text(xi + (i - 0.5) * 0.36, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, [n for _, n in metrics])
        ax.set_ylim(0, 1.1)
        ax.set_title(f"RAGAS metrics (n = {rg['n_queries']} queries)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "rq2_ragas.png", dpi=200)
        plt.close(fig)
        files.append("rq2_ragas.png")
    if h:
        metrics = [("HR", "Hallucination rate"), ("AC", "Answer coverage"), ("accuracy", "Correct responses")]
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        x = np.arange(len(metrics))
        for i, pl in enumerate(PIPELINES):
            vals = [h[pl][m] or 0 for m, _ in metrics]
            ax.bar(x + (i - 0.5) * 0.36, vals, 0.36, label=PIPELINE_NAMES[pl], color=colors[pl])
            for xi, v in zip(x, vals):
                ax.text(xi + (i - 0.5) * 0.36, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
        ax.set_xticks(x, [n for _, n in metrics])
        ax.set_ylim(0, 110)
        ax.set_ylabel("%")
        ax.set_title(f"Human-annotated measures (n = {h['baseline']['N']} responses per pipeline)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "rq2_human.png", dpi=200)
        plt.close(fig)
        files.append("rq2_human.png")
    r3 = res.get("rq3")
    if r3 and r3["n"]:
        groups = r3["reliability"]
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        xs = [g["mean_C"] for g in groups if g["n"]]
        ys = [g["accuracy"] for g in groups if g["n"]]
        ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1, label="Perfect agreement")
        ax.plot(xs, ys, marker="o", color="#1f4e79", label="Confidence groups")
        for g in groups:
            if g["n"]:
                ax.annotate(f"{g['group']} (n={g['n']})", (g["mean_C"], g["accuracy"]), textcoords="offset points",
                            xytext=(6, -12), fontsize=8)
        for edge in (0.33, 0.66):
            ax.axvline(edge, color="#eeeeee", lw=1, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Mean composite confidence C")
        ax.set_ylabel("Human-judged accuracy")
        ax.set_title("Reliability diagram (hallucination-aware responses)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "rq3_reliability.png", dpi=200)
        plt.close(fig)
        files.append("rq3_reliability.png")
        if r3["AUROC"] is not None:
            from sklearn.metrics import roc_curve

            fpr, tpr, _ = roc_curve([r["correct"] for r in r3["rows"]], [r["C"] for r in r3["rows"]])
            fig, ax = plt.subplots(figsize=(4.2, 4))
            ax.plot(fpr, tpr, color="#1f4e79", label=f"C (AUROC {r3['AUROC']:.2f})")
            ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC: C vs correct responses")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(out / "rq3_roc.png", dpi=200)
            plt.close(fig)
            files.append("rq3_roc.png")
            ab = [a for a in r3["ablation"] if a["delta_AUROC"] is not None]
            if ab:
                fig, ax = plt.subplots(figsize=(6, 3.2))
                vals = [a["delta_AUROC"] for a in ab]
                ax.barh([a["name"] for a in ab], vals, color=["#1f4e79" if v >= 0 else "#c0504d" for v in vals])
                ax.axvline(0, color="#666666", lw=0.8)
                for i, v in enumerate(vals):
                    ax.text(v, i, f" {v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
                ax.set_xlabel("dAUROC = AUROC(full) - AUROC(without component)")
                ax.set_title("Leave-one-component-out")
                ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout()
                fig.savefig(out / "rq3_ablation.png", dpi=200)
                plt.close(fig)
                files.append("rq3_ablation.png")
    cl = res["cost_latency"]
    if cl["n"]:
        stages = [s for s in ("retrieval", "generation", "claim_verification", "repair", "post_repair_verification",
                              "ragas_ha", "confidence") if s in cl["stage_mean_s"]]
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.barh(stages[::-1], [cl["stage_mean_s"][s] for s in stages[::-1]], color="#1f4e79")
        ax.set_xlabel("Mean seconds per query (all queries; repair only runs when needed)")
        ax.set_title("Latency by stage")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "latency_stages.png", dpi=200)
        plt.close(fig)
        files.append("latency_stages.png")
    return files


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse(records: list[dict], labels: dict | None, out: Path, run_meta: dict | None = None,
            synthetic_labels: bool = False) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    res = {"n_main_records": len(records), "rq2": rq2(records, labels), "cost_latency": cost_latency(records)}
    if labels:
        res["rq1"] = rq1(labels)
        res["rq3"] = rq3(records, labels)
    figs = _figures(res, out)
    if labels:
        _write_csv(out / "rq3_rows.csv", res["rq3"]["rows"])
        _write_csv(out / "human_responses.csv", list(human_response_table(labels).values()))
    _write_csv(out / "records_summary.csv", [{
        "query_id": r["query_id"], "query_type": r.get("query_type"),
        "baseline_F": (r["baseline"].get("ragas") or {}).get("F"), "baseline_AR": (r["baseline"].get("ragas") or {}).get("AR"),
        "ha_F": r["hallucination_aware"]["ragas"]["F"], "ha_AR": r["hallucination_aware"]["ragas"]["AR"],
        "claims": r["hallucination_aware"]["initial_verification"]["n_claims"],
        "flagged_claims": r["hallucination_aware"]["initial_verification"]["n_hallucinated"],
        "repaired": r["hallucination_aware"]["repair_attempted"],
        **{k: r["hallucination_aware"]["confidence"][k] for k in ("RR", "SS", "F", "AR", "C")},
        "latency_baseline_s": r["latency"]["baseline_s"], "latency_ha_s": r["latency"]["hallucination_aware_s"]}
        for r in records])
    res_json = {k: v for k, v in res.items()}
    if "rq3" in res_json:
        res_json["rq3"] = {k: v for k, v in res["rq3"].items() if k != "rows"}
    (out / "results.json").write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    report = out / "report.md"
    report.write_text(_report(res, figs, run_meta, synthetic_labels), encoding="utf-8")
    return report


def _report(res: dict, figs: list[str], meta: dict | None, synthetic: bool) -> str:
    L = ["# Evaluation results", ""]
    if synthetic:
        L += ["> **SYNTHETIC LABELS - pipeline test only. These numbers are not results and must not be reported.**", ""]
    if meta:
        fp = meta.get("fingerprint", {})
        llm = fp.get("llm", {}) or {}
        env = meta.get("environment", {})
        emb = (fp.get("system") or {}).get("embeddings") or {}
        L += [f"Model: {llm.get('model')} ({llm.get('provider')}), embeddings: {emb.get('model', emb.get('provider'))}, "
              f"top-k {(fp.get('retrieval') or {}).get('top_k')}, RAGAS back-end: {(fp.get('ragas') or {}).get('backend')}.  ",
              f"Machine: {env.get('os')}, {env.get('cpu_count')} logical CPUs"
              f"{', ' + str(env.get('ram_gb')) + ' GB RAM' if env.get('ram_gb') else ''}"
              f"{', GPU ' + env['gpu'] if env.get('gpu') else ''}.", ""]
    if "rq1" in res:
        r = res["rq1"]
        c = r["confusion_binary"]
        L += ["## RQ1 - Claim-level verification accuracy", "",
              f"{r['n_claims']} claims from the initial responses of {r['n_responses']} annotated queries. "
              "Positive class: hallucinated (unsupported or contradicted).", "",
              "| Precision | Recall | F1 |", "|---|---|---|",
              f"| {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['f1'])} |", "",
              "| | Human: hallucinated | Human: supported |", "|---|---|---|",
              f"| **System: hallucinated** | {c['tp']} (TP) | {c['fp']} (FP) |",
              f"| **System: supported** | {c['fn']} (FN) | {c['tn']} (TN) |", "",
              "Three-class labels (rows: human, columns: system):", "",
              "| human \\ system | supported | unsupported | contradicted |", "|---|---|---|---|"]
        for h, row in r["confusion_3class"].items():
            L.append(f"| {h} | {row['supported']} | {row['unsupported']} | {row['contradicted']} |")
        d = r["duplicate_label_consistency"]
        L += ["", f"Supplementary: three-class agreement {_fmt(r['accuracy_3class'])}. "
              f"Claims labelled twice (unrepaired responses appear in both pipelines): {d['identical']}/{d['pairs']} "
              "labelled identically.", ""]
    r2 = res["rq2"]
    L += ["## RQ2 - Baseline vs hallucination-aware RAG", ""]
    for scope, title in (("all_main", "all main queries"), ("annotated", "annotated subset")):
        s = r2["ragas"].get(scope)
        if not s:
            continue
        b, h = s["baseline"], s["hallucination_aware"]
        L += [f"RAGAS ({title}, n = {s['n_queries']}):", "",
              "| Metric | Baseline | Hallucination-aware | Difference |", "|---|---|---|---|",
              f"| Faithfulness F | {_fmt(b['F'])} | {_fmt(h['F'])} | "
              f"{_fmt(None if b['F'] is None or h['F'] is None else h['F'] - b['F'])} |",
              f"| Answer relevancy AR | {_fmt(b['AR'])} | {_fmt(h['AR'])} | "
              f"{_fmt(None if b['AR'] is None or h['AR'] is None else h['AR'] - b['AR'])} |", ""]
        if min(b["F_n"], h["F_n"], b["AR_n"], h["AR_n"]) < s["n_queries"]:
            L += [f"Missing RAGAS values (not computed): F {s['n_queries'] - b['F_n']} / {s['n_queries'] - h['F_n']}, "
                  f"AR {s['n_queries'] - b['AR_n']} / {s['n_queries'] - h['AR_n']} (baseline / HA).", ""]
    hm = r2.get("human")
    if hm:
        b, h = hm["baseline"], hm["hallucination_aware"]
        L += ["Human annotation:", "", "| Measure | Baseline | Hallucination-aware |", "|---|---|---|",
              f"| Hallucination rate HR = N_h/N | {_fmt(b['HR'], pct=True)} ({b['N_h']}/{b['N']}) | "
              f"{_fmt(h['HR'], pct=True)} ({h['N_h']}/{h['N']}) |",
              f"| Answer coverage AC = K_c/K_t | {_fmt(b['AC'], pct=True)} ({b['K_c']}/{b['K_t']}) | "
              f"{_fmt(h['AC'], pct=True)} ({h['K_c']}/{h['K_t']}) |",
              f"| Correct responses (supplementary) | {_fmt(b['accuracy'], pct=True)} | {_fmt(h['accuracy'], pct=True)} |",
              "", f"**HR reduction = HR_B - HR_H = {_fmt(hm['HR_reduction_pp'], 1)} percentage points.**", "",
              "By query type:", "", "| Type | N | HR baseline | HR HA | AC baseline | AC HA |", "|---|---|---|---|---|---|"]
        for qt in b["by_type"]:
            bb, hh = b["by_type"][qt], h["by_type"].get(qt, {})
            L.append(f"| {qt} | {bb['N']} | {_fmt(bb['HR'], pct=True)} | {_fmt(hh.get('HR'), pct=True)} | "
                     f"{_fmt(bb['AC'], pct=True)} | {_fmt(hh.get('AC'), pct=True)} |")
        L.append("")
    s = r2["system"]
    L += [f"System behaviour on all {s['n_queries']} main queries: the verifier flagged "
          f"{s['initial_responses_flagged_by_verifier']} initial responses, {s['repairs']} were repaired, "
          f"{s['post_repair_still_flagged']} repaired responses were still flagged by the post-repair verification, "
          f"{s['final_not_found']} final responses say the information was not found.", ""]
    if "rq3" in res:
        r = res["rq3"]
        lo, hi = r["AUROC_95ci_bootstrap"]
        L += ["## RQ3 - Composite confidence vs human-judged correctness", "",
              f"{r['n']} hallucination-aware final responses ({r['n_correct']} correct)."
              + (f" Excluded because C could not be computed: {', '.join(r['excluded_missing_C'])}." if r["excluded_missing_C"] else ""),
              "", f"**AUROC = {_fmt(r['AUROC'])}**" + (f" (bootstrap 95% CI {lo:.3f}-{hi:.3f}, supplementary)" if lo is not None else ""),
              "", "Reliability (Section 4.7.3):", "", "| Confidence group | Range | n | Mean C | Accuracy |", "|---|---|---|---|---|"]
        for g in r["reliability"]:
            L.append(f"| {g['group']} | {g['range']} | {g['n']} | {_fmt(g['mean_C'])} | {_fmt(g['accuracy'])} |")
        L += ["", "Leave-one-component-out (equal-weight mean of the remaining three):", "",
              "| Removed component | AUROC without it | dAUROC |", "|---|---|---|"]
        for a in r["ablation"]:
            delta = "n/a" if a["delta_AUROC"] is None else f"{a['delta_AUROC']:+.3f}"
            L.append(f"| {a['name']} ({a['removed']}) | {_fmt(a['AUROC'])} | {delta} |")
        L += ["", "A positive dAUROC means the component improves discrimination. Supplementary single-indicator AUROC: "
              + ", ".join(f"{x['indicator']} {_fmt(x['AUROC'])}" for x in r["single_indicator_AUROC"]) + ".", ""]
    cl = res["cost_latency"]
    if cl["n"]:
        lb, lh = cl["latency_s"]["baseline"], cl["latency_s"]["hallucination_aware"]
        ub, uh = cl["per_query_usage_mean"]["baseline"], cl["per_query_usage_mean"]["hallucination_aware"]
        L += ["## Cost and latency (secondary)", "",
              "| | Baseline | Hallucination-aware |", "|---|---|---|",
              f"| Latency mean / median / p95 (s) | {lb['mean']:.1f} / {lb['median']:.1f} / {lb['p95']:.1f} | "
              f"{lh['mean']:.1f} / {lh['median']:.1f} / {lh['p95']:.1f} |",
              f"| LLM calls per query | {ub['llm_calls'] + ub['cached_calls']:.1f} | {uh['llm_calls'] + uh['cached_calls']:.1f} |",
              f"| Prompt / completion tokens per query | {ub['prompt_tokens']:.0f} / {ub['completion_tokens']:.0f} | "
              f"{uh['prompt_tokens']:.0f} / {uh['completion_tokens']:.0f} |",
              "| API cost | 0 (local model) | 0 (local model) |", "",
              "Hallucination-aware latency includes verification, repair (when triggered), post-repair verification, "
              "RAGAS scoring and confidence. Baseline RAGAS scoring is evaluation work and is not counted. "
              f"{cl['cached_share'] * 100:.0f}% of LLM calls were answered from the response cache; their latency is "
              "the one measured when first computed.", ""]
    if figs:
        L += ["## Figures", ""] + [f"![{f}]({f})" for f in figs] + [""]
    return "\n".join(L)
