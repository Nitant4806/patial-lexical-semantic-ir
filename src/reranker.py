"""
Optional cross-encoder reranker (paper: cross-encoder/ms-marco-MiniLM-L-6-v2).

The paper's semantic pipeline retrieves the top-k=25 POIs by embedding
similarity and then reranks them with a cross-encoder, keeping the top-n=10.
This module reproduces that step and records the exact model identity.

Reranking is OPTIONAL.  If the model cannot be loaded the caller can either
skip the reranker (``allow_unavailable=True``) or fail loudly (default).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from . import config
from .data_loader import poi_text


class CrossEncoderReranker:
    """Cross-encoder reranker with explicit model provenance."""

    def __init__(
        self,
        model_name: str = config.RERANKER_MODEL_NAME,
        allow_unavailable: bool = False,
    ):
        self.model_name = model_name
        self.available = False
        self.error: Optional[str] = None
        self.model = None
        try:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(model_name)
            self.available = True
        except Exception as exc:  # pragma: no cover - depends on environment
            self.error = str(exc)
            if not allow_unavailable:
                raise RuntimeError(
                    f"Could not load reranker {model_name!r}: {exc}. "
                    "Install sentence-transformers, or disable reranking."
                ) from exc

    def provenance(self) -> dict:
        from .provenance import _version

        return {
            "reranker_name": self.model_name,
            "reranker_available": self.available,
            "reranker_version": _version("sentence-transformers"),
            "reranker_error": self.error,
        }

    def rerank(
        self,
        query: str,
        pois: Sequence[dict],
        top_n: int = config.PAPER_RERANK_N,
    ) -> List[str]:
        """
        Rerank candidate POIs and return the best ``top_n`` ids.

        If the model is unavailable (only possible with
        ``allow_unavailable=True``) the original order is preserved and the
        caller can record ``reranker_available=False``.
        """
        pois = list(pois)
        if not pois:
            return []
        if not self.available or self.model is None:
            return [p["poi_id"] for p in pois[:top_n]]
        pairs = [(query, poi_text(p)) for p in pois]
        scores = self.model.predict(pairs, show_progress_bar=False)
        order = sorted(
            range(len(pois)),
            key=lambda i: (-float(scores[i]), pois[i]["poi_id"]),
        )
        return [pois[i]["poi_id"] for i in order[:top_n]]
