"""Ingestion: help-centre articles -> 256-token chunks (50 overlap, E5 tokenizer) -> E5 passage embeddings -> ChromaDB."""
from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

from .config import Settings
from .documents import build_chunks
from .embeddings import build_embedder
from .vectorstore import build_index


def ingest(settings: Settings) -> dict:
    source = settings.path("corpus")
    sources_csv = settings.path("sources_csv") if settings.get("sources_csv") else None
    chunks, info = build_chunks(source, settings.get("chunking", {}), sources_csv)
    embedder = build_embedder(settings["embeddings"])
    meta = build_index(chunks, embedder, settings.path("index_dir"), settings.get("vector_store", {}),
                       {"chunking": info, "corpus": str(source)})
    sizes = [c.n_tokens for c in chunks]
    per_doc = collections.Counter(c.doc_id for c in chunks)
    stats = {**meta, "chunk_tokens": {"min": min(sizes), "median": statistics.median(sizes), "max": max(sizes)},
             "chunks_per_article": {"min": min(per_doc.values()), "median": statistics.median(per_doc.values()),
                                    "max": max(per_doc.values())},
             "articles_with_images": len({c.doc_id for c in chunks if c.images})}
    (settings.path("index_dir") / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def corpus_path(settings: Settings) -> Path:
    return settings.path("corpus")
