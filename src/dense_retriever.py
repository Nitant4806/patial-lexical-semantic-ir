"""
Dense retrieval.

Default backend: sentence-transformers all-MiniLM-L6-v2 (384-d, cosine).
Embeddings are cached to disk as a NumPy matrix, so experiments do not rebuild
the index every run.  A TF-IDF+SVD backend is available as a clearly labelled
fallback for machines where PyTorch / sentence-transformers cannot be
installed; it is NOT the model used in the paper and is reported as such.

Qdrant is OPTIONAL and sits behind the same ``VectorStore`` interface.  The
default in-memory NumPy store has no external service dependency.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import List, Optional, Protocol, Sequence

import numpy as np

from . import config
from .data_loader import poi_text


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------
class EmbeddingBackend(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> None:
        ...

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        ...


class SentenceTransformerBackend:
    """Real neural encoder (default: all-MiniLM-L6-v2, 384-d)."""

    is_fallback = False

    def __init__(self, model_name: str = config.DENSE_MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.name = f"sentence_transformers::{model_name}"

    def fit(self, texts: Sequence[str]) -> None:
        return None

    def provenance(self) -> dict:
        from .provenance import _version

        return {
            "encoder_name": self.name,
            "encoder_family": "sentence-transformers",
            "model_name": self.model_name,
            "model_version": _version("sentence-transformers"),
            "dimension": self.dimension,
            "is_fallback": False,
            "device": str(getattr(self.model, "device", "cpu")),
        }

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        embeddings = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


class TfidfSvdBackend:
    """
    Fallback dense-ish backend: TF-IDF followed by TruncatedSVD.

    This is a lexical latent-semantic model, not a neural encoder.  It is used
    ONLY when the caller explicitly passes ``allow_fallback=True``; every
    output records ``fallback_used`` so results are never silently mislabelled.
    """

    is_fallback = True

    def __init__(self, n_components: int = config.EMBEDDING_DIM, seed: int = config.RANDOM_SEED):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.requested_components = n_components
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=seed)
        self.seed = seed
        self.fitted = False
        self.dimension = n_components
        self.name = f"tfidf_svd::{n_components}"

    def provenance(self) -> dict:
        from .provenance import _version

        return {
            "encoder_name": self.name,
            "encoder_family": "tfidf_svd_fallback",
            "model_name": "TfidfVectorizer + TruncatedSVD",
            "model_version": _version("scikit-learn"),
            "dimension": self.dimension,
            "is_fallback": True,
            "device": "cpu",
        }

    def fit(self, texts: Sequence[str]) -> None:
        from sklearn.decomposition import TruncatedSVD

        matrix = self.vectorizer.fit_transform(list(texts))
        max_components = max(2, min(matrix.shape) - 1)
        n_components = min(self.requested_components, max_components)
        if n_components != self.svd.n_components:
            self.svd = TruncatedSVD(n_components=n_components, random_state=self.seed)
            self.name = f"tfidf_svd::{n_components}"
        self.svd.fit(matrix)
        self.fitted = True

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TfidfSvdBackend must be fitted on the corpus first.")
        matrix = self.vectorizer.transform(list(texts))
        vectors = self.svd.transform(matrix).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


def get_dense_backend(
    prefer: str = config.DENSE_BACKEND,
    model_name: Optional[str] = None,
    allow_fallback: bool = False,
):
    """
    Return the requested encoder.

    A TF-IDF+SVD fallback is returned ONLY when ``allow_fallback=True`` (or the
    caller explicitly requests ``tfidf``).  Otherwise this function raises,
    so a run can never silently report MiniLM numbers produced by TF-IDF.
    """
    prefer = (prefer or "auto").lower()
    if prefer in ("tfidf", "tfidf_svd", "fallback"):
        if not allow_fallback:
            raise RuntimeError(
                "The TF-IDF+SVD fallback was requested but allow_fallback=False. "
                "Install sentence-transformers+torch or pass --allow-fallback."
            )
        return TfidfSvdBackend()
    if prefer in ("auto", "sentence-transformers", "sentence_transformers", "minilm"):
        try:
            return SentenceTransformerBackend(model_name or config.DENSE_MODEL_NAME)
        except Exception as exc:  # pragma: no cover - depends on environment
            if not allow_fallback:
                raise RuntimeError(
                    "sentence-transformers is unavailable and fallbacks are disabled. "
                    "Install sentence-transformers and torch (CPU wheel is fine), or "
                    "pass --allow-fallback to run with the TF-IDF+SVD fallback."
                ) from exc
            print(f"[dense] sentence-transformers unavailable ({exc}); using EXPLICIT TF-IDF+SVD fallback.")
            return TfidfSvdBackend()
    raise ValueError(f"Unknown dense backend {prefer!r}")


# ---------------------------------------------------------------------------
# In-memory NumPy vector store with disk cache
# ---------------------------------------------------------------------------
class DenseRetriever:
    """Cosine-similarity search over cached document embeddings."""

    def __init__(
        self,
        pois: Sequence[dict],
        backend: Optional[EmbeddingBackend] = None,
        cache_dir: Path = config.EMBEDDING_CACHE_DIR,
        corpus_tag: str = "",
        force_rebuild: bool = False,
    ):
        self.pois = list(pois)
        self.ids = [p["poi_id"] for p in self.pois]
        self.texts = [poi_text(p) for p in self.pois]
        self.backend = backend or get_dense_backend()
        self.backend_name = self.backend.name
        from .provenance import encoder_provenance

        self.provenance = encoder_provenance(self.backend)
        self.fallback_used = bool(self.provenance.get("fallback_used"))

        tag = corpus_tag or self._ids_hash(self.ids)
        self.corpus_tag = tag
        self.cache_dir = Path(cache_dir) / config.safe_name(self.backend_name) / config.safe_name(tag)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.emb_path = self.cache_dir / "embeddings.npy"
        self.meta_path = self.cache_dir / "metadata.json"

        self.fingerprint = self._fingerprint()
        self.cache_hit = False
        self.build_time_s = 0.0
        self.embeddings = self._load_or_build(force_rebuild=force_rebuild)

    # -- cache helpers -----------------------------------------------------
    @staticmethod
    def _ids_hash(ids: Sequence[str]) -> str:
        return hashlib.md5("|".join(ids).encode("utf-8")).hexdigest()[:12]

    def _fingerprint(self) -> str:
        payload = self.backend_name + "\n" + "\n".join(self.texts)
        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def _cache_matches(self) -> bool:
        if not (self.emb_path.exists() and self.meta_path.exists()):
            return False
        try:
            with open(self.meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            return meta.get("fingerprint") == self.fingerprint and meta.get("ids") == self.ids
        except Exception:
            return False

    def _load_or_build(self, force_rebuild: bool) -> np.ndarray:
        if not force_rebuild and self._cache_matches():
            embeddings = np.load(self.emb_path).astype(np.float32)
            self.cache_hit = True
            self.backend.fit(self.texts)  # needed for query encoding in fallback
            return embeddings

        start = time.perf_counter()
        self.backend.fit(self.texts)
        embeddings = self.backend.encode(self.texts)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = (embeddings / norms).astype(np.float32)
        self.build_time_s = time.perf_counter() - start

        np.save(self.emb_path, embeddings)
        with open(self.meta_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "backend_name": self.backend_name,
                    "encoder": self.provenance,
                    "fallback_used": self.fallback_used,
                    "corpus_tag": self.corpus_tag,
                    "fingerprint": self.fingerprint,
                    "ids": self.ids,
                    "n_docs": len(self.ids),
                    "dim": int(embeddings.shape[1]),
                    "build_time_s": self.build_time_s,
                },
                handle,
                ensure_ascii=False,
            )
        return embeddings

    # -- retrieval ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.ids)

    def scores(self, query: str) -> np.ndarray:
        query_vec = self.backend.encode([query])[0].astype(np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
        return self.embeddings @ query_vec

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        eligible_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """
        Return ranked POI ids (highest cosine similarity first).

        ``eligible_ids`` implements the spatial pre-filter: only those ids can
        enter the ranking, even though the embedding matrix is global.
        """
        scores = self.scores(query)
        allowed = set(eligible_ids) if eligible_ids is not None else None
        order = sorted(
            range(len(self.ids)),
            key=lambda i: (-float(scores[i]), self.ids[i]),
        )
        ranked = [self.ids[i] for i in order if allowed is None or self.ids[i] in allowed]
        return ranked[:top_k] if top_k is not None else ranked


# ---------------------------------------------------------------------------
# Optional Qdrant vector store
# ---------------------------------------------------------------------------
class QdrantVectorStore:
    """
    OPTIONAL Qdrant backend (not required by the project).

    Enable only if you have run ``docker-compose up qdrant`` and loaded the
    embeddings.  Requires ``qdrant-client``.  The default NumPy store is used
    everywhere in the reported experiments.
    """

    def __init__(self, collection: str, url: Optional[str] = None):
        try:
            from qdrant_client import QdrantClient
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install qdrant-client to use the optional Qdrant backend.") from exc
        self.client = QdrantClient(url=url or config.os.getenv("QDRANT_URL", "http://localhost:6333"))
        self.collection = collection

    def search(self, query_vector, top_k: int = 10):
        return self.client.search(
            collection_name=self.collection,
            query_vector=list(map(float, query_vector)),
            limit=top_k,
        )
