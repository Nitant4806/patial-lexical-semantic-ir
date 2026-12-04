"""
Run provenance: encoder identity, library versions and fallback flags.

Every experiment artefact must be able to answer three questions:

1. Which encoder actually produced the document/query vectors?
2. Which model *version* (package version + model id) was used?
3. Was any silent fallback used (e.g. TF-IDF+SVD instead of MiniLM)?

``get_dense_backend`` refuses to fall back unless the caller explicitly allows
it, and every result file embeds the dictionary returned by
``encoder_provenance``.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from typing import Optional


def _version(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except Exception:
        return None


def library_versions() -> dict:
    """Versions of the libraries that can change retrieval behaviour."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": _version("numpy"),
        "sentence-transformers": _version("sentence-transformers"),
        "transformers": _version("transformers"),
        "torch": _version("torch"),
        "rank-bm25": _version("rank_bm25") or _version("rank-bm25"),
        "scikit-learn": _version("scikit-learn"),
    }


def encoder_provenance(backend) -> dict:
    """
    Describe the encoder behind a dense backend.

    ``backend`` may be a ``SentenceTransformerBackend``, a
    ``TfidfSvdBackend`` or any object exposing ``name`` and optionally
    ``model_name`` / ``is_fallback`` / ``provenance()``.
    """
    if backend is None:
        return {
            "encoder_name": None,
            "model_name": None,
            "model_version": None,
            "dimension": None,
            "is_fallback": True,
            "fallback_used": True,
        }
    if hasattr(backend, "provenance"):
        payload = dict(backend.provenance())
    else:
        payload = {
            "encoder_name": getattr(backend, "name", type(backend).__name__),
            "model_name": getattr(backend, "model_name", None),
            "dimension": getattr(backend, "dimension", None),
            "is_fallback": getattr(backend, "is_fallback", False),
        }
    payload.setdefault("is_fallback", False)
    payload["fallback_used"] = bool(payload["is_fallback"])
    payload["libraries"] = library_versions()
    return payload


def require_no_fallback(provenance: dict, allow_fallback: bool = False) -> None:
    """Raise if a fallback encoder slipped into a run that forbids it."""
    if provenance.get("fallback_used") and not allow_fallback:
        raise RuntimeError(
            "A fallback encoder was selected but fallbacks are not allowed for "
            f"this run: {provenance.get('encoder_name')}. Install "
            "sentence-transformers + torch, or pass --allow-fallback and "
            "report the fallback explicitly."
        )
