"""RQ3: How effectively does the composite confidence score (retrieval relevance R, semantic similarity S,
RAGAS faithfulness F and RAGAS answer relevancy AR) predict human-judged answer correctness, and which
components contribute most?

Protocol
  1. export_answers  takes the answers the confidence gate has to judge (pre-gate answers of configs A and B
                     on the chosen split; answers where the model itself abstained are left out) and writes a
                     blind sheet: question, official reference answer with its evidence quotes, system answer.
                     Annotators never see the confidence score or its components.
                     Labels: correct / partially_correct / incorrect. For unanswerable questions the reference
                     says the documentation does not answer the question, so any substantive answer is incorrect.
  2. evaluate        joins the human labels with the confidence components logged at run time and reports:
                       - AUROC of every component and of the composite C, with bootstrap 95% CIs, and paired
                         bootstrap tests of C against each single component
                       - Spearman correlation with the ordinal label (incorrect 0, partially 0.5, correct 1)
                       - a logistic regression on standardised components: coefficients with bootstrap CIs
                       - repeated stratified k-fold cross-validated AUROC of the full model, of each component
                         alone, and of the model without each component (drop-one ablation = contribution)
                       - calibration (Brier score, ECE) and accuracy-coverage curve of C
                       - agreement of the LLM judge's correctness labels with the human labels (Cohen's kappa)
The composite C was fitted on the calibration split with judge labels, so it is evaluated here on separate
questions against independent human labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..confidence import SIGNALS, SIGNAL_LABELS

CORRECTNESS = ["correct", "partially_correct", "incorrect"]
ORDINAL = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}
UNANSWERABLE_REFERENCE = "The official documentation does not answer this question; a correct response says so."


# ------------------------------------------------------------------ export

def export_answers(run_dir: Path, questions: dict[str, dict], out_dir: Path) -> tuple[Path, Path]:
    items: dict[tuple[str, str], dict] = {}
    for cfg in ("A", "B"):
        path = run_dir / f"{cfg}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["model_abstained"]:
                    continue
                key = (r["question_id"], re.sub(r"\s+", " ", r["pre_gate_answer"].strip().lower()))
                if key in items:
                    items[key]["configs"].append(cfg)
                    continue
                q = questions.get(r["question_id"], {})
                items[key] = {
                    "item_id": f"{r['question_id']}-{cfg}",
                    "question_id": r["question_id"], "configs": [cfg], "question": r["question"],
                    "answerable": bool(q.get("answerable", r.get("answerable", True))),
                    "type": q.get("type", ""),
                    "reference": q.get("reference") or UNANSWERABLE_REFERENCE,
                    "evidence": q.get("evidence", []),
                    "answer": r["pre_gate_answer"],
                    "signals": r["signals"],
                    "judge_correctness": (r.get("judge") or {}).get("correctness"),
                    "judge_hallucinated": (r.get("judge") or {}).get("hallucinated"),
                }
    if not items:
        raise ValueError(f"No answers found in {run_dir}. Run `python -m harag evaluate` first.")
    rows = sorted(items.values(), key=lambda it: it["item_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "answers_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for it in rows:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    sheet = out_dir / "answers_to_label.csv"
    pd.DataFrame([{
        "item_id": it["item_id"], "question": it["question"], "reference_answer": it["reference"],
        "official_evidence": "\n".join(f"- {e}" for e in it["evidence"]), "system_answer": it["answer"],
        "human_correctness": "", "notes": "",
    } for it in rows]).to_csv(sheet, index=False)
    return sheet, manifest


def load_labels(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, dtype=str).fillna("")
    out = {}
    for _, row in df.iterrows():
        lab = row["human_correctness"].strip().lower().replace(" ", "_")
        if lab in ("partial", "partially"):
            lab = "partially_correct"
        if lab in ORDINAL:
            out[row["item_id"]] = lab
    return out


# ------------------------------------------------------------------ statistics helpers

def _auroc(y, s) -> float | None:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def bootstrap_auroc(y: np.ndarray, scores: dict[str, np.ndarray], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {k: [] for k in scores}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        for k, s in scores.items():
            out[k].append(_auroc(y[idx], s[idx]))
    return {k: np.asarray(v) for k, v in out.items()}


def cv_auroc(X: np.ndarray, y: np.ndarray, folds: int, repeats: int, seed: int) -> tuple[float, float, np.ndarray]:
    """Mean and SD of repeated stratified k-fold AUROC of a standardised logistic regression; out-of-fold
    probabilities of the first repeat are returned for calibration analysis."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    k = int(min(folds, np.bincount(y).min()))
    if k < 2:
        return float("nan"), float("nan"), np.full(len(y), np.nan)
    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats, random_state=seed)
    aucs, oof = [], np.full(len(y), np.nan)
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        if len(set(y[te])) > 1:
            aucs.append(_auroc(y[te], p))
        if i < k:
            oof[te] = p
    return float(np.mean(aucs)), float(np.std(aucs)), oof


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


# ------------------------------------------------------------------ evaluation

def evaluate(manifest: Path, label_files: list[Path], out_dir: Path, partial: str = "incorrect",
             ragas_csvs: list[Path] | None = None, n_boot: int = 2000, folds: int = 5, repeats: int = 20,
             seed: int = 42) -> dict:
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, cohen_kappa_score
    from sklearn.preprocessing import StandardScaler

    with manifest.open(encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    annotations = [load_labels(p) for p in label_files]
    human = annotations[0]
    if not human:
        raise ValueError(f"No labels in {label_files[0]}: fill human_correctness with correct/partially_correct/incorrect.")
    data = [it for it in items if it["item_id"] in human]
    if partial == "exclude":
        data = [it for it in data if human[it["item_id"]] != "partially_correct"]
    labels = [human[it["item_id"]] for it in data]
    y = np.array([1 if (l == "correct" or (l == "partially_correct" and partial == "correct")) else 0 for l in labels])
    ordinal = np.array([ORDINAL[l] for l in labels])

    feats = {k: np.array([it["signals"].get(k, 0.0) for it in data], float) for k in SIGNALS}
    feats["confidence"] = np.array([it["signals"]["confidence"] for it in data], float)
    feats["equal_weight_mean"] = np.mean([feats[k] for k in SIGNALS], axis=0)
    # optional: official RAGAS library scores for the same answers
    if ragas_csvs:
        ragas = {}
        for p in ragas_csvs:
            if p.exists():
                df = pd.read_csv(p)
                cfg = df["config"].iloc[0] if "config" in df.columns and len(df) else p.stem.split("_")[-1]
                for _, row in df.iterrows():
                    ragas[(str(row["question_id"]), str(row.get("config", cfg)))] = row
        for col, name in (("faithfulness", "ragas_faithfulness"), ("answer_relevancy", "ragas_answer_relevancy")):
            vals = []
            for it in data:
                row = next((ragas[(it["question_id"], c)] for c in it["configs"] if (it["question_id"], c) in ragas), None)
                vals.append(float(row[col]) if row is not None and col in row and pd.notna(row[col]) else np.nan)
            if np.isfinite(vals).sum() >= 0.8 * len(vals) and len(vals):
                feats[name] = np.nan_to_num(np.array(vals), nan=0.0)

    summary: dict = {"n_items_labelled": len(data), "n_items_total": len(items), "partial_counted_as": partial,
                     "label_distribution": pd.Series(labels).value_counts().to_dict(),
                     "positive_rate": float(y.mean()) if len(y) else None}
    if len(set(y)) < 2:
        raise ValueError("Need both correct and not-correct answers among the labelled items.")

    # 1. discrimination of every component and of the composite
    boots = bootstrap_auroc(y, feats, n_boot, seed)
    disc = {}
    for k, s in feats.items():
        if np.ptp(s) == 0:  # constant score: correlation undefined
            rho, p = float("nan"), float("nan")
        else:
            rho, p = spearmanr(s, ordinal)
        b = boots[k]
        disc[k] = {"auroc": _auroc(y, s), "auroc_ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
                   "spearman_rho": float(rho), "spearman_p": float(p)}
    summary["discrimination"] = disc
    # paired test: composite vs each single component
    paired = {}
    for k in SIGNALS:
        d = boots["confidence"] - boots[k]
        paired[k] = {"delta_auroc": disc["confidence"]["auroc"] - disc[k]["auroc"],
                     "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                     "p_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
    summary["composite_vs_component"] = paired

    # 2. logistic regression on standardised components (importance with bootstrap CIs)
    X = np.column_stack([feats[k] for k in SIGNALS])
    Xs = StandardScaler().fit_transform(X)
    model = LogisticRegression(max_iter=1000).fit(Xs, y)
    rng = np.random.default_rng(seed)
    coefs = []
    for _ in range(min(n_boot, 1000)):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        coefs.append(LogisticRegression(max_iter=1000).fit(Xs[idx], y[idx]).coef_[0])
    coefs = np.array(coefs)
    summary["logistic_regression"] = {
        k: {"std_coef": float(model.coef_[0][i]), "odds_ratio_per_sd": float(np.exp(model.coef_[0][i])),
            "ci95": [float(np.quantile(coefs[:, i], 0.025)), float(np.quantile(coefs[:, i], 0.975))]}
        for i, k in enumerate(SIGNALS)}

    # 3. cross-validated AUROC: full model, single components, drop-one ablation
    full_mean, full_sd, oof = cv_auroc(X, y, folds, repeats, seed)
    cv = {"full_model": {"auroc": full_mean, "sd": full_sd}, "single": {}, "drop_one": {}}
    for i, k in enumerate(SIGNALS):
        m, sd, _ = cv_auroc(X[:, [i]], y, folds, repeats, seed)
        cv["single"][k] = {"auroc": m, "sd": sd}
        keep = [j for j in range(len(SIGNALS)) if j != i]
        m2, sd2, _ = cv_auroc(X[:, keep], y, folds, repeats, seed)
        cv["drop_one"][k] = {"auroc_without": m2, "sd": sd2, "contribution": full_mean - m2}
    summary["cross_validation"] = cv
    ranking = sorted(SIGNALS, key=lambda k: -cv["drop_one"][k]["contribution"])
    summary["component_ranking_by_contribution"] = ranking

    # 4. calibration and selective answering with C
    c = feats["confidence"]
    summary["calibration"] = {"brier_C": float(brier_score_loss(y, np.clip(c, 0, 1))), "ece_C": _ece(np.clip(c, 0, 1), y)}
    if np.isfinite(oof).all():
        summary["calibration"].update({"brier_cv_logistic": float(brier_score_loss(y, oof)), "ece_cv_logistic": _ece(oof, y)})
    order = np.argsort(-c)
    acc = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    cov = np.arange(1, len(y) + 1) / len(y)
    summary["accuracy_coverage"] = {"aurc_error": float(np.mean(1 - acc)),
                                    "accuracy_at_coverage": {f"{q:.0%}": float(acc[max(0, int(q * len(y)) - 1)])
                                                             for q in (0.5, 0.7, 0.8, 0.9, 1.0)}}

    # 5. LLM judge vs human correctness
    jl = [(human[it["item_id"]], it.get("judge_correctness")) for it in data if it.get("judge_correctness") in ORDINAL]
    if jl:
        h3, j3 = zip(*jl)
        hb = [int(v == "correct") for v in h3]
        jb = [int(v == "correct") for v in j3]
        summary["judge_vs_human"] = {"n": len(jl), "kappa_3class": float(cohen_kappa_score(h3, j3, labels=CORRECTNESS)),
                                     "kappa_binary": float(cohen_kappa_score(hb, jb)) if len(set(hb + jb)) > 1 else None,
                                     "agreement": float(np.mean([a == b for a, b in zip(h3, j3)]))}
    if len(annotations) > 1:
        common = sorted(set(annotations[0]) & set(annotations[1]))
        if common:
            a3 = [annotations[0][i] for i in common]; b3 = [annotations[1][i] for i in common]
            summary["inter_annotator"] = {"n": len(common),
                                          "kappa_3class": float(cohen_kappa_score(a3, b3, labels=CORRECTNESS)),
                                          "weighted_kappa_quadratic": float(cohen_kappa_score(
                                              [ORDINAL[v] * 2 for v in a3], [ORDINAL[v] * 2 for v in b3], weights="quadratic"))}

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"item_id": it["item_id"], "question_id": it["question_id"], "configs": ",".join(it["configs"]),
                   "answerable": it["answerable"], "human_correctness": human[it["item_id"]], "y_correct": int(yy),
                   **{k: feats[k][i] for k in feats}, "judge_correctness": it.get("judge_correctness")}
                  for i, (it, yy) in enumerate(zip(data, y))]).to_csv(out_dir / "rq3_items.csv", index=False)
    (out_dir / "rq3_summary.json").write_text(json.dumps(_clean(summary), indent=2), encoding="utf-8")
    _figures(summary, feats, y, c, out_dir)
    (out_dir / "rq3_report.md").write_text(_report(summary), encoding="utf-8")
    return summary


def _clean(obj):
    """NaN/inf -> None so the summary is strict JSON."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


# ------------------------------------------------------------------ figures and report

def _figures(summary: dict, feats: dict, y: np.ndarray, c: np.ndarray, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    names = {**SIGNAL_LABELS, "confidence": "C composite (calibrated)", "equal_weight_mean": "Equal-weight mean",
             "ragas_faithfulness": "RAGAS library faithfulness", "ragas_answer_relevancy": "RAGAS library answer relevancy"}
    # ROC curves
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for k, s in feats.items():
        fpr, tpr, _ = roc_curve(y, s)
        lw = 2.6 if k == "confidence" else 1.3
        ax.plot(fpr, tpr, lw=lw, label=f"{names.get(k, k)} ({summary['discrimination'][k]['auroc']:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#bbb", lw=1)
    ax.set_xlabel("False positive rate (incorrect answers accepted)")
    ax.set_ylabel("True positive rate (correct answers accepted)")
    ax.set_title("Predicting human-judged correctness (AUROC)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "rq3_roc.png", dpi=150); plt.close(fig)
    # coefficients and ablation
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    lr = summary["logistic_regression"]
    ks = list(SIGNALS)
    coef = [lr[k]["std_coef"] for k in ks]
    err = [[coef[i] - lr[k]["ci95"][0] for i, k in enumerate(ks)], [lr[k]["ci95"][1] - coef[i] for i, k in enumerate(ks)]]
    a1.barh([names[k] for k in ks], coef, xerr=err, color="#4c8fd6", capsize=3)
    a1.axvline(0, color="#999", lw=1); a1.invert_yaxis()
    a1.set_title("Standardised logistic coefficients (95% CI)", fontsize=9, loc="left")
    contrib = [summary["cross_validation"]["drop_one"][k]["contribution"] for k in ks]
    a2.barh([names[k] for k in ks], contrib, color="#2a9d6f"); a2.axvline(0, color="#999", lw=1); a2.invert_yaxis()
    a2.set_title("Drop-one ablation: CV AUROC lost without component", fontsize=9, loc="left")
    a2.set_yticklabels([])
    fig.tight_layout(); fig.savefig(fig_dir / "rq3_importance.png", dpi=150); plt.close(fig)
    # accuracy-coverage
    order = np.argsort(-c)
    acc = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    cov = np.arange(1, len(y) + 1) / len(y)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(cov, acc, color="#2a9d6f", lw=2)
    ax.axhline(y.mean(), ls="--", color="#bbb", lw=1)
    ax.text(0.02, y.mean() + 0.01, "answer everything", fontsize=7, color="#777")
    ax.set_xlabel("Coverage (answers kept, most confident first)"); ax.set_ylabel("Share correct (human)")
    ax.set_ylim(0, 1.02); ax.set_title("Accuracy–coverage using C", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(fig_dir / "rq3_accuracy_coverage.png", dpi=150); plt.close(fig)


def _report(s: dict) -> str:
    f = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # noqa: E731
    names = {**SIGNAL_LABELS, "confidence": "C composite (calibrated)", "equal_weight_mean": "Equal-weight mean of R, S, F, AR",
             "ragas_faithfulness": "RAGAS library faithfulness", "ragas_answer_relevancy": "RAGAS library answer relevancy"}
    lines = ["# RQ3 – Confidence score vs human-judged correctness", "",
             f"Labelled answers: {s['n_items_labelled']} of {s['n_items_total']} · labels: {s['label_distribution']} · "
             f"partially correct counted as: {s['partial_counted_as']}", "",
             "## Discrimination", "", "| Score | AUROC [95% CI] | Spearman ρ (ordinal) | p |", "| --- | --- | --- | --- |"]
    for k, v in s["discrimination"].items():
        lines.append(f"| {names.get(k, k)} | {f(v['auroc'])} [{f(v['auroc_ci95'][0])}, {f(v['auroc_ci95'][1])}] | "
                     f"{f(v['spearman_rho'])} | {f(v['spearman_p'])} |")
    lines += ["", "## Composite vs single components (paired bootstrap)", "",
              "| Component | ΔAUROC (C − component) [95% CI] | p |", "| --- | --- | --- |"]
    for k, v in s["composite_vs_component"].items():
        lines.append(f"| {names[k]} | {f(v['delta_auroc'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}] | {f(v['p_two_sided'])} |")
    cv = s["cross_validation"]
    lines += ["", "## Which components contribute most", "",
              f"Cross-validated AUROC of the logistic model with all four components: {f(cv['full_model']['auroc'])} "
              f"(SD {f(cv['full_model']['sd'])}).", "",
              "| Component | Std. coefficient [95% CI] | Odds ratio per SD | CV AUROC alone | CV AUROC without | Contribution |",
              "| --- | --- | --- | --- | --- | --- |"]
    for k in s["component_ranking_by_contribution"]:
        lr = s["logistic_regression"][k]
        lines.append(f"| {names[k]} | {f(lr['std_coef'])} [{f(lr['ci95'][0])}, {f(lr['ci95'][1])}] | {f(lr['odds_ratio_per_sd'])} | "
                     f"{f(cv['single'][k]['auroc'])} | {f(cv['drop_one'][k]['auroc_without'])} | {f(cv['drop_one'][k]['contribution'])} |")
    cal = s["calibration"]
    lines += ["", "## Calibration and selective answering", "",
              f"- Brier score of C: {f(cal['brier_C'])} · ECE of C: {f(cal['ece_C'])}"
              + (f" · cross-validated logistic model: Brier {f(cal.get('brier_cv_logistic'))}, ECE {f(cal.get('ece_cv_logistic'))}"
                 if "brier_cv_logistic" in cal else ""),
              "- Share correct when keeping the most confident answers: "
              + ", ".join(f"{k} coverage → {f(v)}" for k, v in s["accuracy_coverage"]["accuracy_at_coverage"].items())]
    if "judge_vs_human" in s:
        j = s["judge_vs_human"]
        lines += [f"- LLM judge vs human correctness on {j['n']} answers: κ (3-class) = {f(j['kappa_3class'])}, "
                  f"κ (correct vs not) = {f(j['kappa_binary'])}, agreement = {f(j['agreement'])}"]
    if "inter_annotator" in s:
        ia = s["inter_annotator"]
        lines += [f"- Inter-annotator agreement on {ia['n']} answers: κ = {f(ia['kappa_3class'])}, "
                  f"quadratic weighted κ = {f(ia['weighted_kappa_quadratic'])}"]
    lines += ["", "![ROC](figures/rq3_roc.png)", "", "![Importance](figures/rq3_importance.png)", "",
              "![Accuracy-coverage](figures/rq3_accuracy_coverage.png)", "", "Per-answer data: `rq3_items.csv`."]
    return "\n".join(lines) + "\n"
