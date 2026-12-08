"""Document loading and chunking (Section 4.2.2).

Corpus formats
  - articles.jsonl   one article per line: doc_id, title, url, text, images, ... (written by `harag fetch`)
  - a folder of .md / .txt / .pdf / .docx files

Chunking strategies
  - fixed_tokens (thesis configuration): fixed-length windows of `chunk_size` tokens with `overlap` tokens,
    counted with the embedding model's tokenizer (E5-base-v2). Windows are cut at the tokenizer's character
    offsets, so chunk text keeps its original spelling and capitalisation.
  - sections: paragraph-aware chunks that do not cross headings (used by the bundled example dataset).
Every chunk keeps the article title and URL as metadata for source references.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

SUPPORTED = {".md", ".txt", ".pdf", ".docx"}


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    url: str = ""
    images: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    url: str = ""
    chunk_index: int = 0
    n_tokens: int = 0
    images: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Chunk":
        known = {k: d[k] for k in Chunk.__dataclass_fields__ if k in d}
        return Chunk(**known)


# ------------------------------------------------------------------ loading

def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if suffix == ".docx":
        import docx

        d = docx.Document(str(path))
        out = []
        for p in d.paragraphs:
            style = (p.style.name or "").lower() if p.style is not None else ""
            if p.text.strip():
                level = "".join(ch for ch in style if ch.isdigit()) or "2"
                out.append(("#" * int(level) + " " if style.startswith("heading") else "") + p.text.strip())
        return "\n\n".join(out)
    raise ValueError(f"Unsupported file type: {path}")


def load_documents(source: Path) -> list[Document]:
    if source.is_file() and source.suffix == ".jsonl":
        docs = []
        with source.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    docs.append(Document(d["doc_id"], d.get("title", ""), d["text"], d.get("url", ""),
                                         d.get("images", []), {k: d.get(k) for k in ("category", "section")}))
        return docs
    if source.is_dir():
        jsonl = source / "articles.jsonl"
        if jsonl.exists():
            return load_documents(jsonl)
        docs = []
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED:
                text = read_file(path)
                m = re.search(r"^#\s+(.+)$", text, re.M)
                docs.append(Document(str(path.relative_to(source)), m.group(1).strip() if m else path.stem, text))
        return docs
    raise FileNotFoundError(f"Corpus not found: {source}. Run `python -m harag fetch` first.")


def load_sources(csv_path: Path) -> dict[str, dict]:
    """Optional doc_id -> {title, url} map (used by the example dataset)."""
    import csv

    if not csv_path.exists():
        return {}
    with csv_path.open(encoding="utf-8") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


# ------------------------------------------------------------------ tokenizers

class _RegexTokenizer:
    """Offline stand-in for the E5 tokenizer: words and punctuation with character offsets."""

    name = "regex-approximation"

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


class _HFTokenizer:
    def __init__(self, model: str) -> None:
        from transformers import AutoTokenizer  # installed with sentence-transformers

        self.tok = AutoTokenizer.from_pretrained(model)
        self.name = model

    def offsets(self, text: str) -> list[tuple[int, int]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False,
                       verbose=False)
        return [tuple(o) for o in enc["offset_mapping"]]


def get_tokenizer(model: str | None):
    if not model or model == "regex":
        return _RegexTokenizer()
    return _HFTokenizer(model)


# ------------------------------------------------------------------ chunking

def _cid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def fixed_token_chunks(doc: Document, tokenizer, chunk_size: int = 256, overlap: int = 50) -> list[Chunk]:
    text = doc.text.strip()
    offs = tokenizer.offsets(text)
    if not offs:
        return []
    step = max(chunk_size - overlap, 1)
    chunks = []
    start = 0
    while True:
        window = offs[start : start + chunk_size]
        a, b = window[0][0], window[-1][1]
        body = text[a:b].strip()
        # nearest heading above the window start, for display only
        heads = re.findall(r"^#{1,6}\s+(.+)$", text[:a + 1], re.M)
        section = heads[-1].strip() if heads else doc.title
        i = len(chunks)
        chunks.append(Chunk(_cid(doc.doc_id, i, a, b), doc.doc_id, doc.title, section, body, doc.url, i,
                            len(window), [im.get("src", "") for im in doc.images]))
        if start + chunk_size >= len(offs):
            break
        start += step
    return chunks


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def _blocks_with_sections(text: str) -> list[tuple[str, str]]:
    section, blocks, paragraph, code = "", [], [], None

    def flush() -> None:
        if paragraph:
            blocks.append((section, " ".join(paragraph).strip()))
            paragraph.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            if code is None:
                flush()
                code = []
            else:
                if code:
                    blocks.append((section, "Code: " + " ; ".join(code)))
                code = None
            continue
        if code is not None:
            if line:
                code.append(line)
            continue
        m = _HEADING.match(line)
        if m:
            flush()
            section = m.group(2).strip()
            continue
        if not line:
            flush()
            continue
        if re.match(r"^\|?\s*-{3,}", line):
            continue
        if line.startswith(("- ", "* ", "|")) or re.match(r"^\d+\.\s", line):
            flush()
            blocks.append((section, line.strip("| ").replace(" | ", "; ")))
            continue
        paragraph.append(line)
    flush()
    return blocks


def section_chunks(doc: Document, chunk_size: int = 180, overlap: int = 30) -> list[Chunk]:
    blocks = _blocks_with_sections(doc.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    cur_section = blocks[0][0] if blocks else ""

    def emit() -> None:
        if current:
            body = "\n".join(current)
            i = len(chunks)
            chunks.append(Chunk(_cid(doc.doc_id, i, body), doc.doc_id, doc.title, cur_section or doc.title,
                                body, doc.url, i, len(body.split()), [im.get("src", "") for im in doc.images]))

    for section, block in blocks:
        n_now = sum(len(b.split()) for b in current)
        if current and (section != cur_section or n_now + len(block.split()) > chunk_size):
            emit()
            current = [" ".join(" ".join(current).split()[-overlap:])] if section == cur_section and overlap else []
            cur_section = section
        current.append(block)
    emit()
    return chunks


def build_chunks(source: Path, cfg: dict, sources_csv: Path | None = None) -> tuple[list[Chunk], dict]:
    docs = load_documents(source)
    if not docs:
        raise FileNotFoundError(f"No documents found in {source}")
    if sources_csv:
        meta = load_sources(sources_csv)
        for d in docs:
            if d.doc_id in meta:
                d.title = meta[d.doc_id].get("title") or d.title
                d.url = meta[d.doc_id].get("url") or d.url
    strategy = cfg.get("strategy", "fixed_tokens")
    size, overlap = int(cfg.get("chunk_size", 256)), int(cfg.get("overlap", 50))
    chunks: list[Chunk] = []
    if strategy == "fixed_tokens":
        tok = get_tokenizer(cfg.get("tokenizer"))
        for d in docs:
            chunks.extend(fixed_token_chunks(d, tok, size, overlap))
        info = {"tokenizer": tok.name}
    elif strategy == "sections":
        for d in docs:
            chunks.extend(section_chunks(d, size, overlap))
        info = {"tokenizer": "words"}
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    info.update({"strategy": strategy, "chunk_size": size, "overlap": overlap, "documents": len(docs),
                 "chunks": len(chunks)})
    return chunks, info


def save_chunks(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
