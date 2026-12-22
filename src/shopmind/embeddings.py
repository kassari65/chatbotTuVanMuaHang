"""Pluggable semantic embedding engine for Hybrid Search & RecSys.

Supports:
- gemini: Google Gemini Embedding API (gemini-embedding-001, 768-dim) — zero local RAM, best Vietnamese semantics!
- fastembed: Local ONNX multilingual-MiniLM-L12-v2 (384-dim)
- tfidf: Ultra-lightweight offline TF-IDF + SVD fallback (256-dim)
"""

from __future__ import annotations

import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from shopmind.config import DATA_DIR, settings
from shopmind.text_utils import strip_accents


GEMINI_EMBED_DIM = 768


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class EmbeddingEngine:
    """Unified embedding interface for indexing documents and encoding queries."""

    def __init__(self, provider: str | None = None) -> None:
        self.provider = (provider or settings.embedding_provider or "gemini").lower()
        self._fastembed_model = None
        self._gemini_client = None
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_svd: TruncatedSVD | None = None
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _get_fastembed(self):
        if self._fastembed_model is None:
            from fastembed import TextEmbedding

            cache_dir = DATA_DIR / "model_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._fastembed_model = TextEmbedding(
                    model_name=settings.embedding_model_local,
                    cache_dir=str(cache_dir),
                    local_files_only=True,
                )
            except Exception:
                self._fastembed_model = TextEmbedding(
                    model_name=settings.embedding_model_local,
                    cache_dir=str(cache_dir),
                )
        return self._fastembed_model

    def _get_gemini(self):
        if self._gemini_client is None:
            from google import genai
            from google.genai import types

            self._gemini_client = genai.Client(
                api_key=settings.gemini_api_key.strip(),
                http_options=types.HttpOptions(timeout=15000),
            )
        return self._gemini_client

    def fit_and_embed_documents(
        self,
        texts: Sequence[str],
        tfidf_artifact_path: Path | None = None,
    ) -> tuple[np.ndarray, str]:
        """Embed catalog documents; falls back cleanly to fastembed -> tfidf if API unavailable."""
        if self.provider == "gemini" and settings.gemini_api_key.strip():
            try:
                from google.genai import types

                client = self._get_gemini()
                all_vecs: list[list[float]] = []
                batch_size = 64
                for i in range(0, len(texts), batch_size):
                    batch = list(texts[i : i + batch_size])
                    res = client.models.embed_content(
                        model=settings.embedding_model_gemini,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type="RETRIEVAL_DOCUMENT",
                            output_dimensionality=GEMINI_EMBED_DIM,
                        ),
                    )
                    for emb in res.embeddings:
                        all_vecs.append(emb.values)
                return _l2_normalize(np.array(all_vecs, dtype=np.float32)), "gemini"
            except Exception as exc:
                print(f"[Embeddings] gemini embedding failed ({exc}); falling back to tfidf.")
                self.provider = "tfidf"

        if self.provider == "fastembed":
            try:
                model = self._get_fastembed()
                use_e5_prefix = "e5" in settings.embedding_model_local.lower()
                inputs = [f"passage: {t}" for t in texts] if use_e5_prefix else list(texts)
                vecs = np.array(list(model.embed(inputs)), dtype=np.float32)
                return _l2_normalize(vecs), "fastembed"
            except Exception as exc:
                print(f"[Embeddings] fastembed failed ({exc}); falling back to tfidf.")
                self.provider = "tfidf"

        # Offline TF-IDF + SVD fallback
        folded = [f"{t} {strip_accents(t)}" for t in texts]
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
        tfidf_mat = vec.fit_transform(folded)
        n_comp = min(256, max(16, min(tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = svd.fit_transform(tfidf_mat).astype(np.float32)

        self._tfidf_vectorizer = vec
        self._tfidf_svd = svd
        if tfidf_artifact_path is not None:
            tfidf_artifact_path.parent.mkdir(parents=True, exist_ok=True)
            with tfidf_artifact_path.open("wb") as f:
                pickle.dump({"vectorizer": vec, "svd": svd}, f)
        return _l2_normalize(dense), "tfidf"

    def load_tfidf_artifact(self, path: Path) -> bool:
        if not path.exists():
            return False
        with path.open("rb") as f:
            payload = pickle.load(f)
        self._tfidf_vectorizer = payload["vectorizer"]
        self._tfidf_svd = payload["svd"]
        return True

    def embed_query(self, query: str) -> np.ndarray | None:
        q = (query or "").strip()
        if not q:
            return None
        cache_key = f"{self.provider}:{q.lower()}"
        if cache_key in self._query_cache:
            self._query_cache.move_to_end(cache_key)
            return self._query_cache[cache_key]

        vec: np.ndarray | None = None
        if self.provider == "gemini" and settings.gemini_api_key.strip():
            try:
                from google.genai import types

                client = self._get_gemini()
                res = client.models.embed_content(
                    model=settings.embedding_model_gemini,
                    contents=q,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_QUERY",
                        output_dimensionality=GEMINI_EMBED_DIM,
                    ),
                )
                vec = _l2_normalize(np.array(res.embeddings[0].values, dtype=np.float32))
            except Exception:
                return None

        elif self.provider == "fastembed":
            try:
                model = self._get_fastembed()
                q_in = f"query: {q}" if "e5" in settings.embedding_model_local.lower() else q
                vec = _l2_normalize(np.array(list(model.embed([q_in])), dtype=np.float32)[0])
            except Exception:
                return None

        elif self.provider == "tfidf" and self._tfidf_vectorizer is not None and self._tfidf_svd is not None:
            folded = f"{q} {strip_accents(q)}"
            raw = self._tfidf_svd.transform(self._tfidf_vectorizer.transform([folded]))[0].astype(np.float32)
            vec = _l2_normalize(raw)

        if vec is not None:
            self._query_cache[cache_key] = vec
            if len(self._query_cache) > 256:
                self._query_cache.popitem(last=False)
        return vec


def save_embedding_index(
    path: Path,
    product_ids: Sequence[str],
    vectors: np.ndarray,
    provider: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(path),
        product_ids=np.array(list(product_ids), dtype=object),
        vectors=vectors.astype(np.float32),
        provider=np.array([provider], dtype=object),
    )


def load_embedding_index(path: Path) -> tuple[list[str], np.ndarray, str] | None:
    if not path.exists():
        return None
    data = np.load(str(path), allow_pickle=True)
    product_ids = [str(x) for x in data["product_ids"].tolist()]
    vectors = data["vectors"].astype(np.float32)
    provider = str(data["provider"][0])
    return product_ids, vectors, provider
