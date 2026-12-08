"""Vector stores.

ChromaStore (thesis configuration): a persistent ChromaDB collection with an HNSW index. Default HNSW
parameters are kept except the distance function, which is set to cosine. ChromaDB reports cosine distance;
cosine similarity = 1 - distance. Embeddings are computed by our own E5 embedder (with the "passage: " prefix)
and passed to ChromaDB, so ChromaDB never embeds anything itself.

NumpyStore: exact cosine search in memory, used by the offline profile and the tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .documents import Chunk, load_chunks, save_chunks
from .embeddings import Embedder


@dataclass
class Hit:
    chunk: Chunk
    similarity: float                 # cosine similarity query <-> chunk (raw, -1..1)
    vector: np.ndarray | None = None  # chunk embedding (used for semantic similarity)
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        c = self.chunk
        return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "url": c.url, "section": c.section,
                "chunk_index": c.chunk_index, "similarity": round(float(self.similarity), 4),
                "rerank_score": None if self.rerank_score is None else round(float(self.rerank_score), 4),
                "text": c.text}


class VectorStore:
    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        raise NotImplementedError


class NumpyStore(VectorStore):
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks, self.vectors = chunks, vectors.astype(np.float32)

    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        scores = self.vectors @ query_vec.astype(np.float32)
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i]), self.vectors[i]) for i in order]

    def save(self, folder: Path) -> None:
        np.save(folder / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, folder: Path) -> "NumpyStore":
        return cls(load_chunks(folder / "chunks.jsonl"), np.load(folder / "vectors.npy"))


class ChromaStore(VectorStore):
    def __init__(self, folder: Path, collection: str) -> None:
        import chromadb  # imported lazily

        self.client = chromadb.PersistentClient(path=str(folder / "chroma"))
        self.collection_name = collection
        self.collection = None

    def create(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:  # noqa: BLE001  (collection did not exist)
            pass
        try:  # chromadb >= 1.0: configuration API
            self.collection = self.client.create_collection(
                self.collection_name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        except (TypeError, ValueError):  # older chromadb: metadata key
            self.collection = self.client.create_collection(
                self.collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def open(self) -> None:
        self.collection = self.client.get_collection(self.collection_name, embedding_function=None)

    def add(self, chunks: list[Chunk], vectors: np.ndarray, batch: int = 1000) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self.collection.add(
                ids=[c.chunk_id for c in part],
                embeddings=[v.tolist() for v in vectors[i:i + batch]],
                documents=[c.text for c in part],
                metadatas=[{"doc_id": c.doc_id, "title": c.title, "url": c.url, "section": c.section,
                            "chunk_index": c.chunk_index, "n_tokens": c.n_tokens,
                            "images": "\n".join(c.images)} for c in part],
            )

    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        res = self.collection.query(query_embeddings=[query_vec.astype(np.float32).tolist()], n_results=k,
                                    include=["documents", "metadatas", "distances", "embeddings"])
        hits = []
        for cid, doc, meta, dist, emb in zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                                             res["distances"][0], res["embeddings"][0]):
            chunk = Chunk(cid, meta.get("doc_id", ""), meta.get("title", ""), meta.get("section", ""), doc,
                          meta.get("url", ""), int(meta.get("chunk_index", 0)), int(meta.get("n_tokens", 0)),
                          [s for s in (meta.get("images") or "").split("\n") if s])
            hits.append(Hit(chunk, 1.0 - float(dist), np.asarray(emb, dtype=np.float32)))
        return hits


def build_index(chunks: list[Chunk], embedder: Embedder, folder: Path, store_cfg: dict, extra_meta: dict) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    texts = [c.text for c in chunks]
    embedder.fit(texts)
    vectors = embedder.embed(texts, "passage")
    save_chunks(chunks, folder / "chunks.jsonl")
    embedder.save(folder)
    provider = store_cfg.get("provider", "chroma")
    if provider == "chroma":
        store = ChromaStore(folder, store_cfg.get("collection", "help_center"))
        store.create()
        store.add(chunks, vectors)
    elif provider == "numpy":
        NumpyStore(chunks, vectors).save(folder)
    else:
        raise ValueError(f"Unknown vector store: {provider}")
    meta = {"embedder": embedder.describe(), "vector_store": provider, "dimensions": int(vectors.shape[1]),
            "n_chunks": len(chunks), **extra_meta}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_index(folder: Path, embedder: Embedder, store_cfg: dict) -> VectorStore:
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No index in {folder}. Run `python -m harag ingest` first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["embedder"] != embedder.describe():
        raise RuntimeError(f"Index was built with {meta['embedder']} but the config uses {embedder.describe()}. "
                           "Run ingest again.")
    embedder.load(folder)
    provider = store_cfg.get("provider", "chroma")
    if meta.get("vector_store") != provider:
        raise RuntimeError(f"Index uses {meta.get('vector_store')} but the config uses {provider}. Run ingest again.")
    if provider == "chroma":
        store = ChromaStore(folder, store_cfg.get("collection", "help_center"))
        store.open()
        return store
    return NumpyStore.load(folder)
