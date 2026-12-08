"""RQ1: How accurately does claim-level context-grounded verification identify claims that are unsupported
by, or contradict, the retrieved context, compared with human labels?

Protocol
  1. export_claims  takes every claim the system produced on the chosen split: the claims of the baseline
                    draft answers (config A) and of the repaired answers (config B, only where a repair
                    happened). Each claim keeps the passages that were retrieved for its answer.
                    Annotators label each claim blind (they never see a verifier's verdict) as
                    supported / unsupported / contradicted (or unclear, which is excluded).
  2. evaluate       runs every verifier on exactly the same claims and passages and compares its verdicts
                    with the human labels.

Detection is the binary task: positive = the claim is NOT supported (unsupported or contradicted).
Reported per verifier: precision, recall, F1, specificity, balanced accuracy, Cohen's kappa and MCC with
bootstrap 95% confidence intervals, the 3-class confusion matrix and macro-F1, answer-level detection
(an answer is hallucinated if any of its claims is not supported), and for verifiers with a continuous
score (NLI) the ROC and precision-recall curves against the human labels.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["supported", "unsupported", "contradicted"]
VALID = set(LABELS)


# ------------------------------------------------------------------ export

def collect_claims(run_dir: Path) -> list[dict]:
    items = []
    for cfg, field in (("A", "draft_verification"), ("B", "verification")):
        path = run_dir / f"{cfg}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if cfg == "B" and not r.get("repaired"):
                    continue  # unrepaired B answers are identical to A's drafts
                answer = r["draft_answer"] if cfg == "A" else r["pre_gate_answer"]
                claims = (r.get(field) or {}).get("claims", [])
                for k, c in enumerate(claims, start=1):
                    items.append({
                        "claim_id": f"{r['question_id']}-{cfg}-{k}",
                        "question_id": r["question_id"],
                        "source": "baseline draft" if cfg == "A" else "repaired answer",
                        "answer_id": f"{r['question_id']}-{cfg}",
                        "question": r["question"],
                        "answer": answer,
                        "claim": c["claim"],
                        "contexts": [h["text"] for h in r["retrieved"]],
                        "answerable": r.get("answerable", True),
                    })
    # identical claims for the same question (e.g. repair kept a sentence) are labelled once
    seen, unique = set(), []
    for it in items:
        key = (it["question_id"], it["claim"].strip().lower())
        if key not in seen:
            seen.add(key)
            unique.append(it)
    return unique


def export_claims(run_dir: Path, out_dir: Path, n: int | None = None, seed: int = 42) -> tuple[Path, Path]:
    items = collect_claims(run_dir)
    if not items:
        raise ValueError(f"No claims found in {run_dir}. Run `python -m harag evaluate` first.")
    if n and n < len(items):
        items = random.Random(seed).sample(items, n)  # uniform sample: keeps estimates unbiased
    items.sort(key=lambda it: it["claim_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "claims_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    sheet = out_dir / "claims_to_label.csv"
    pd.DataFrame([{
        "claim_id": it["claim_id"], "question": it["question"], "answer": it["answer"], "claim": it["claim"],
        "context": "\n\n".join(f"[{i}] {c}" for i, c in enumerate(it["contexts"], start=1)),
        "human_label": "", "notes": "",
    } for it in items]).to_csv(sheet, index=False)
    return sheet, manifest


# ------------------------------------------------------------------ labels

def load_labels(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, dtype=str).fillna("")
    out = {}
    for _, row in df.iterrows():
        label = row["human_label"].strip().lower()
        if label in VALID:
            out[row["claim_id"]] = label
    return out


def inter_annotator(a: dict[str, str], b: dict[str, str]) -> dict:
    from sklearn.metrics import cohen_kappa_score

    common = sorted(set(a) & set(b))
    if not common:
        return {"n": 0}
    x = [a[i] for i in common]
    y = [b[i] for i in common]
    xb = [int(v != "supported") for v in x]
    yb = [int(v != "supported") for v in y]
    return {"n": len(common),
            "kappa_3class": float(cohen_kappa_score(x, y, labels=LABELS)),
            "kappa_binary": float(cohen_kappa_score(xb, yb)),
            "raw_agreement": float(np.mean([p == q for p, q in zip(x, y)]))}


# ------------------------------------------------------------------ metrics

def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

    t, p = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((t == 1) & (p == 1)).sum()); fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum()); tn = int(((t == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": int(len(t)), "positives": int(t.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "specificity": spec,
            "accuracy": float((t == p).mean()) if len(t) else 0.0,
            "balanced_accuracy": (rec + spec) / 2,
            "kappa": float(cohen_kappa_score(t, p)) if len(set(t)) > 1 or len(set(p)) > 1 else 0.0,
            "mcc": float(matthews_corrcoef(t, p)) if len(set(t)) > 1 and len(set(p)) > 1 else 0.0}


def bootstrap_binary(y_true: list[int], y_pred: list[int], n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    t, p = np.asarray(y_true), np.asarray(y_pred)
    stats = {k: [] for k in ("precision", "recall", "f1", "kappa", "balanced_accuracy")}
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        m = binary_metrics(t[idx].tolist(), p[idx].tolist())
        for k in stats:
            stats[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in stats.items()}


def multiclass_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "labels": LABELS,
        "confusion_matrix [human rows x verifier cols]": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(LABELS)},
        "macro_f1": float(np.mean(f)),
        "kappa_3class": float(cohen_kappa_score(y_true, y_pred, labels=LABELS)),
    }


def answer_level(items: list[dict], human: dict[str, str], pred: dict[str, str]) -> dict:
    by_answer: dict[str, list[str]] = {}
    for it in items:
        if it["claim_id"] in human:
            by_answer.setdefault(it["answer_id"], []).append(it["claim_id"])
    t = [int(any(human[c] != "supported" for c in cids)) for cids in by_answer.values()]
    p = [int(any(pred[c] != "supported" for c in cids)) for cids in by_answer.values()]
    return binary_metrics(t, p)


# ------------------------------------------------------------------ evaluation

def run_verifiers(items: list[dict], verifiers: dict, progress=None) -> dict[str, dict[str, dict]]:
    """Returns {verifier: {claim_id: {"label": ..., "score": ...}}}; claims of one answer are verified together."""
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it["answer_id"], []).append(it)
    out: dict[str, dict[str, dict]] = {}
    for name, verifier in verifiers.items():
        preds = {}
        for gi, group in enumerate(groups.values(), start=1):
            ver = verifier.verify([it["claim"] for it in group], group[0]["contexts"])
            for it, v in zip(group, ver.claims):
                preds[it["claim_id"]] = {"label": v.label, "score": v.score}
            if progress:
                progress(name, gi, len(groups))
        out[name] = preds
    return out


def evaluate(manifest: Path, label_files: list[Path], verifiers: dict, out_dir: Path,
             n_boot: int = 2000, seed: int = 42, progress=None) -> dict:
    with manifest.open(encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    annotations = [load_labels(p) for p in label_files]
    human = annotations[0]
    if not human:
        raise ValueError(f"No labels in {label_files[0]}: fill human_label with supported/unsupported/contradicted.")
    labelled = [it for it in items if it["claim_id"] in human]
    predictions = run_verifiers(labelled, verifiers, progress)

    y_true_bin = [int(human[it["claim_id"]] != "supported") for it in labelled]
    y_true_3 = [human[it["claim_id"]] for it in labelled]
    summary = {"n_claims_labelled": len(labelled), "n_claims_total": len(items),
               "human_label_distribution": pd.Series(y_true_3).value_counts().to_dict(),
               "verifiers": {}}
    if len(annotations) > 1:
        summary["inter_annotator"] = inter_annotator(annotations[0], annotations[1])

    rows = []
    for name, preds in predictions.items():
        y_pred_3 = [preds[it["claim_id"]]["label"] for it in labelled]
        y_pred_bin = [int(v != "supported") for v in y_pred_3]
        res = {"binary": binary_metrics(y_true_bin, y_pred_bin),
               "binary_ci95": bootstrap_binary(y_true_bin, y_pred_bin, n_boot, seed),
               "three_class": multiclass_metrics(y_true_3, y_pred_3),
               "answer_level": answer_level(labelled, human, {k: v["label"] for k, v in preds.items()})}
        scores = [preds[it["claim_id"]]["score"] for it in labelled]
        if len(set(scores)) > 2 and len(set(y_true_bin)) > 1:  # continuous support score (e.g. NLI entailment)
            from sklearn.metrics import average_precision_score, roc_auc_score

            unsupported_score = [1 - s for s in scores]
            res["auroc"] = float(roc_auc_score(y_true_bin, unsupported_score))
            res["average_precision"] = float(average_precision_score(y_true_bin, unsupported_score))
        summary["verifiers"][name] = res
        for it, yt, yp, sc in zip(labelled, y_true_3, y_pred_3, scores):
            rows.append({"verifier": name, "claim_id": it["claim_id"], "source": it["source"], "claim": it["claim"],
                         "human_label": yt, "verifier_label": yp, "support_score": sc,
                         "agree_binary": (yt != "supported") == (yp != "supported")})

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "rq1_claim_predictions.csv", index=False)
    (out_dir / "rq1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _figures(summary, rows, out_dir)
    (out_dir / "rq1_report.md").write_text(_report(summary), encoding="utf-8")
    return summary


# ------------------------------------------------------------------ figures and report

def _figures(summary: dict, rows: list[dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    names = list(summary["verifiers"])
    # 1. detection metrics with CIs
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("kappa", "Cohen's κ")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        v = summary["verifiers"][name]
        vals = [v["binary"][m] for m, _ in metrics]
        lo = [vals[j] - v["binary_ci95"][m][0] for j, (m, _) in enumerate(metrics)]
        hi = [v["binary_ci95"][m][1] - vals[j] for j, (m, _) in enumerate(metrics)]
        xs = [x + (i - (len(names) - 1) / 2) * width for x in range(len(metrics))]
        ax.bar(xs, vals, width, yerr=[lo, hi], capsize=3, label=name)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([l for _, l in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_title("Detecting unsupported claims vs human labels (95% bootstrap CI)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "rq1_detection_metrics.png", dpi=150)
    plt.close(fig)
    # 2. confusion matrices
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        cm = np.array(summary["verifiers"][name]["three_class"]["confusion_matrix [human rows x verifier cols]"])
        ax.imshow(cm, cmap="Blues")
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() / 2 else "black")
        short = ["supp.", "unsupp.", "contr."]
        ax.set_xticks(range(3)); ax.set_xticklabels(short, fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(short, fontsize=8)
        ax.set_xlabel("verifier"); ax.set_ylabel("human")
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "rq1_confusion_matrices.png", dpi=150)
    plt.close(fig)
    # 3. ROC / PR for continuous verifiers
    cont = [n for n in names if "auroc" in summary["verifiers"][n]]
    if cont:
        from sklearn.metrics import precision_recall_curve, roc_curve

        df = pd.DataFrame(rows)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.6))
        for name in cont:
            d = df[df["verifier"] == name]
            y = (d["human_label"] != "supported").astype(int)
            s = 1 - d["support_score"]
            fpr, tpr, _ = roc_curve(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            a1.plot(fpr, tpr, label=f"{name} (AUROC {summary['verifiers'][name]['auroc']:.2f})")
            a2.plot(rec, prec, label=f"{name} (AP {summary['verifiers'][name]['average_precision']:.2f})")
        a1.plot([0, 1], [0, 1], ls="--", color="#bbb")
        a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate"); a1.set_title("ROC", fontsize=10)
        a2.set_xlabel("Recall"); a2.set_ylabel("Precision"); a2.set_title("Precision–recall", fontsize=10)
        for a in (a1, a2):
            a.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "rq1_roc_pr.png", dpi=150)
        plt.close(fig)


def _report(summary: dict) -> str:
    f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["# RQ1 – Claim-level verification accuracy", "",
             f"Labelled claims: {summary['n_claims_labelled']} of {summary['n_claims_total']} · "
             f"human labels: {summary['human_label_distribution']}", ""]
    if "inter_annotator" in summary:
        ia = summary["inter_annotator"]
        lines += [f"Inter-annotator agreement on {ia.get('n', 0)} claims: κ (binary) = {f(ia.get('kappa_binary'))}, "
                  f"κ (3-class) = {f(ia.get('kappa_3class'))}, raw agreement = {f(ia.get('raw_agreement'))}", ""]
    lines += ["## Detecting claims that are not supported (positive = unsupported or contradicted)", "",
              "| Verifier | Precision | Recall | F1 [95% CI] | Specificity | Balanced acc. | Cohen's κ | MCC | AUROC |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, v in summary["verifiers"].items():
        b, ci = v["binary"], v["binary_ci95"]
        lines.append(f"| {name} | {f(b['precision'])} | {f(b['recall'])} | {f(b['f1'])} [{f(ci['f1'][0])}, {f(ci['f1'][1])}] | "
                     f"{f(b['specificity'])} | {f(b['balanced_accuracy'])} | {f(b['kappa'])} | {f(b['mcc'])} | {f(v.get('auroc'))} |")
    lines += ["", "## Three classes (supported / unsupported / contradicted)", "",
              "| Verifier | Macro-F1 | κ (3-class) | F1 supported | F1 unsupported | F1 contradicted |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, v in summary["verifiers"].items():
        t = v["three_class"]
        pc = t["per_class"]
        lines.append(f"| {name} | {f(t['macro_f1'])} | {f(t['kappa_3class'])} | {f(pc['supported']['f1'])} | "
                     f"{f(pc['unsupported']['f1'])} | {f(pc['contradicted']['f1'])} |")
    lines += ["", "## Answer-level hallucination detection (answer flagged if any claim is not supported)", "",
              "| Verifier | Answers | Precision | Recall | F1 | κ |", "| --- | --- | --- | --- | --- | --- |"]
    for name, v in summary["verifiers"].items():
        a = v["answer_level"]
        lines.append(f"| {name} | {a['n']} | {f(a['precision'])} | {f(a['recall'])} | {f(a['f1'])} | {f(a['kappa'])} |")
    lines += ["", "![Detection metrics](figures/rq1_detection_metrics.png)", "",
              "![Confusion matrices](figures/rq1_confusion_matrices.png)", "",
              "![ROC and PR](figures/rq1_roc_pr.png)", "",
              "Per-claim predictions: `rq1_claim_predictions.csv`."]
    return "\n".join(lines) + "\n"
