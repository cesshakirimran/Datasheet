"""Draws docs/architecture.png (the thesis architecture, with the module that implements each box)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BLUE, GREY, LINE, TXT, SUB = "#e8eef6", "#f3f3f3", "#7a8797", "#1b2733", "#5b6875"

fig, ax = plt.subplots(figsize=(11, 14))
ax.set_xlim(0, 110)
ax.set_ylim(16, 172)
ax.axis("off")


def box(x, y, w, h, title, sub="", mod="", fill=BLUE, size=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=LINE, lw=1))
    cy = y + h / 2
    if sub or mod:
        ax.text(x + w / 2, cy + (1.6 if sub and mod else 1.0), title, ha="center", va="center", fontsize=size,
                fontweight="bold", color=TXT)
        ax.text(x + w / 2, cy - (0.6 if mod else 1.4), sub, ha="center", va="center", fontsize=size - 2.5, color=SUB)
        if mod:
            ax.text(x + w / 2, cy - 2.6, mod, ha="center", va="center", fontsize=7.5, color="#2f5f8f", family="monospace")
    else:
        ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=size, color=TXT)


def line(x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color=LINE, lw=1.2)


ax.text(2, 169, "Hallucination-aware RAG knowledge base - architecture", fontsize=15, fontweight="bold", color=TXT)
cx, w, h = 30, 50, 7.5
steps = [("Web of Science Help Center", "Zendesk Help Center API, Requests + BeautifulSoup", "harag/sources/zendesk.py"),
         ("Document preparation", "256-token chunks, 50-token overlap (E5 tokenizer), title + URL", "harag/documents.py"),
         ("E5-base-v2 embeddings", "768-d, 'passage: ' / 'query: ' prefixes, CPU", "harag/embeddings.py"),
         ("ChromaDB", "HNSW index, cosine distance", "harag/vectorstore.py"),
         ("Dense retrieval", "top 5 chunks, no reranking", "harag/pipeline.py"),
         ("LLM answer generation", "Qwen2.5-7B-Instruct Q4_K_M via Ollama, temperature 0", "harag/llm.py, prompts.py")]
ys = []
y = 155
for t, s, m in steps:
    box(cx, y, w, h, t, s, m)
    ys.append(y)
    y -= 10.5
for a, b in zip(ys, ys[1:]):
    line(cx + w / 2, a, cx + w / 2, b + h)
box(5, ys[4] + 1.5, 18, 4.5, "User query", fill=GREY)
line(23, ys[4] + 3.75, cx, ys[4] + 3.75)
ax.text(cx + w / 2 + 1.5, ys[5] - 2.2, "same retrieved context and same initial answer for both pipelines", ha="left",
        fontsize=8, color=SUB, style="italic")

top = ys[5] - 4
line(cx + w / 2, ys[5], cx + w / 2, top)
line(23, top, 77, top)
line(23, top, 23, top - 3)
line(77, top, 77, top - 3)

# baseline
bx, bw = 3, 40
ax.add_patch(FancyBboxPatch((bx, top - 3 - 34), bw, 34, boxstyle="round,pad=0.4,rounding_size=1.5", fc="white", ec=LINE))
ax.text(bx + bw / 2, top - 6.5, "Baseline RAG pipeline", ha="center", fontsize=12, fontweight="bold", color=TXT)
ax.text(bx + bw / 2, top - 9.5, "no verification or repair", ha="center", fontsize=9, color=SUB)
by = top - 18
for t in ("Retrieved context", "Initial answer", "Output: answer + sources"):
    box(bx + 4, by, bw - 8, 5, t, fill=GREY, size=10)
    if t != "Output: answer + sources":
        line(bx + bw / 2, by, bx + bw / 2, by - 3)
    by -= 8

# hallucination-aware
hx, hw = 50, 57
ax.add_patch(FancyBboxPatch((hx, 37), hw, top - 3 - 37, boxstyle="round,pad=0.4,rounding_size=1.5", fc="white", ec=LINE))
ax.text(hx + hw / 2, top - 6.5, "Hallucination-aware RAG pipeline", ha="center", fontsize=12, fontweight="bold", color=TXT)
items = [("Claim extraction (LLM, JSON)", "harag/verifier.py"),
         ("Claim-level context-grounded verification\nLLM-as-a-judge: supported / unsupported / contradicted", "harag/verifier.py"),
         ("Generative repair - one attempt, only if a claim\nis unsupported or contradicted", "harag/pipeline.py"),
         ("Post-repair verification - one pass (recorded)", "harag/pipeline.py"),
         ("Composite confidence  C = (RR + SS + F + AR) / 4\nRR, SS: (cos + 1) / 2;  F, AR: RAGAS", "harag/confidence.py, ragas_metrics.py"),
         ("Output: final answer + source articles + confidence", "app.py (Streamlit)")]
iy = top - 10.5
for i, (t, m) in enumerate(items):
    hh = 6.8 if "\n" in t else 5.2
    ax.add_patch(FancyBboxPatch((hx + 3, iy - hh), hw - 6, hh, boxstyle="round,pad=0.3,rounding_size=1", fc=BLUE if i == 4 else GREY,
                                ec=LINE))
    ax.text(hx + hw / 2, iy - hh / 2 + 0.7, t, ha="center", va="center", fontsize=8.8, color=TXT, linespacing=1.3)
    ax.text(hx + hw - 4, iy - hh + 0.9, m, ha="right", va="center", fontsize=6.5, color="#2f5f8f", family="monospace")
    if i < len(items) - 1:
        line(hx + hw / 2, iy - hh, hx + hw / 2, iy - hh - 2.3)
    iy -= hh + 2.3

# research questions
for i, (t, sub) in enumerate([("RQ1  Verification accuracy", "system vs human claim labels: P, R, F1"),
                              ("RQ2  Response reliability", "RAGAS F, AR; HR, HR reduction, AC"),
                              ("RQ3  Confidence scoring", "AUROC, reliability groups, leave-one-out")]):
    box(3 + i * 35.5, 22, 33, 8, t, sub, fill=GREY, size=10)
ax.text(55, 18.5, "evaluation: harag/evaluation/experiment.py, annotation.py (blind Excel workbook), analysis.py",
        ha="center", fontsize=7.5, color="#2f5f8f", family="monospace")

out = Path(__file__).with_name("architecture.png")
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print(out)
