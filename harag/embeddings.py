"""Embedding back-ends. All return L2-normalised float32 matrices, so a dot product is a cosine similarity.

E5 models (thesis: intfloat/e5-base-v2, 768 dimensions, CPU) expect the prefixes "query: " for queries and
"passage: " for passages. `embed(texts, kind)` applies the prefix for kind = "query" or "passage".
"""
from __future__ import annotations

import json
import pickle
import urllib.request
from pathlib import Path

import numpy as np


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class Embedder:
    name = "base"
    query_prefix = ""
    passage_prefix = ""

    def fit(self, texts: list[str]) -> None:
        pass

    def _encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        prefix = self.query_prefix if kind == "query" else self.passage_prefix
        return _normalise(self._encode([prefix + t for t in texts]))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts, "passage")

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text], "query")[0]

    def save(self, folder: Path) -> None:
        pass

    def load(self, folder: Path) -> None:
        pass

    def describe(self) -> dict:
        return {"provider": self.name}


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model: str, query_prefix: str = "query: ", passage_prefix: str = "passage: ",
                 device: str = "cpu", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer  # heavy, imported lazily

        self.model_name, self.device, self.batch_size = model, device, batch_size
        self.query_prefix, self.passage_prefix = query_prefix or "", passage_prefix or ""
        self.model = SentenceTransformer(model, device=device)
        self.max_seq_length = getattr(self.model, "max_seq_length", 512)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model_name, "query_prefix": self.query_prefix,
                "passage_prefix": self.passage_prefix}


class OllamaEmbedder(Embedder):
    """Embeddings from Ollama's /api/embed endpoint (alternative to sentence-transformers)."""

    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", query_prefix: str = "",
                 passage_prefix: str = "") -> None:
        self.model_name, self.url = model, base_url.rstrip("/").removesuffix("/v1") + "/api/embed"
        self.query_prefix, self.passage_prefix = query_prefix, passage_prefix

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 32):
            req = urllib.request.Request(self.url, data=json.dumps({"model": self.model_name, "input": texts[i:i + 32]}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                out.extend(json.loads(resp.read())["embeddings"])
        return np.array(out)

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model_name}


class TfidfEmbedder(Embedder):
    """Offline fallback fitted on the corpus (lexical, not semantic). For smoke tests only."""

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
        self.fitted = False

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)
        self.fitted = True

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TfidfEmbedder must be fitted (run `ingest`) before use")
        return self.vectorizer.transform(texts).toarray()

    def save(self, folder: Path) -> None:
        with (folder / "tfidf.pkl").open("wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, folder: Path) -> None:
        with (folder / "tfidf.pkl").open("rb") as f:
            self.vectorizer = pickle.load(f)
        self.fitted = True


def build_embedder(cfg: dict) -> Embedder:
    provider = cfg.get("provider", "sentence-transformers")
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(cfg["model"], cfg.get("query_prefix", "query: "),
                                           cfg.get("passage_prefix", "passage: "), cfg.get("device", "cpu"))
    if provider == "ollama":
        return OllamaEmbedder(cfg["model"], cfg.get("base_url", "http://localhost:11434"),
                              cfg.get("query_prefix", ""), cfg.get("passage_prefix", ""))
    if provider == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unknown embeddings provider: {provider}")
