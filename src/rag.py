"""
Retrieval-Augmented Generation (RAG) over the retrieved POIs.

Providers (all optional; retrieval experiments never call an LLM):
    * Ollama (default, local/free): LLM_PROVIDER=ollama
    * Hugging Face transformers:    LLM_PROVIDER=hf
    * OpenAI-compatible endpoint:   LLM_PROVIDER=openai
    * none / extractive fallback:   LLM_PROVIDER=none

The prompt instructs the model to answer only from the supplied POIs and to
cite their titles.  ``check_faithfulness`` is a deliberately simple check:
does the answer mention a POI title that was not retrieved?
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Dict, List, Optional, Sequence

import requests

from . import config
from .data_loader import poi_text

SYSTEM_PROMPT = (
    "You are a tourist guide in Madrid. Answer the user's question using ONLY the "
    "points of interest (POIs) provided in the context. Cite POIs by their exact "
    "title. Do not invent places, facts, prices or opening hours. If the context "
    "does not contain a matching POI, say clearly that you cannot find it. Keep the "
    "answer concise and in plain natural language."
)


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def build_context(pois: Sequence[dict], max_items: int = 8) -> str:
    """Format the top-N retrieved POIs as a compact, grounded context block."""
    lines = []
    for index, poi in enumerate(pois[:max_items], start=1):
        distance = poi.get("distance_km")
        distance_txt = f" | distance={distance:.2f} km" if distance is not None else ""
        lines.append(
            f"[{index}] {poi['title']} | relevance={poi['relevance']} | "
            f"price={poi.get('price', 'n/a')} | "
            f"occupancy={poi.get('occupancy', 'n/a')}/{poi.get('capacity', 'n/a')}"
            f"{distance_txt}\n{poi.get('description', '')}"
        )
    return "\n\n".join(lines) if lines else "(no POIs retrieved)"


def build_prompt(query: str, pois: Sequence[dict], max_items: int = 8) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context POIs:\n{build_context(pois, max_items=max_items)}\n\n"
        f"User question: {query}\n"
        f"Answer (cite only the POIs above):"
    )


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
class OllamaProvider:
    name = "ollama"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 120):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def available(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return response.status_code == 200
        except Exception:
            return False

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "seed": config.RANDOM_SEED},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()


class OpenAICompatProvider:
    name = "openai"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


class HFProvider:
    name = "hf"

    def __init__(self, model: Optional[str] = None):
        self.model_name = model or os.getenv("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self._pipeline = None

    def available(self) -> bool:
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401

            return True
        except Exception:
            return False

    def _load(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto" if os.getenv("HF_DEVICE_MAP") else None,
            )
        return self._pipeline

    def generate(self, prompt: str) -> str:
        generator = self._load()
        output = generator(
            prompt,
            max_new_tokens=int(os.getenv("HF_MAX_NEW_TOKENS", "256")),
            do_sample=False,
            return_full_text=False,
        )
        return output[0]["generated_text"].strip()


def _extractive_answer(query: str, pois: Sequence[dict], max_items: int = 8) -> str:
    """Deterministic, faithful fallback used when no LLM is configured."""
    if not pois:
        return "I could not find any point of interest matching your question in the selected area."
    lines = [
        f"Based only on the {min(len(pois), max_items)} retrieved POIs, the best matches are:"
    ]
    for index, poi in enumerate(pois[:max_items], start=1):
        lines.append(f"{index}. {poi['title']} — {poi.get('description', '')}")
    return "\n".join(lines)


class RAGGenerator:
    """Provider-agnostic RAG wrapper with a faithful extractive fallback."""

    def __init__(self, provider=None, provider_name: str = "none"):
        self.provider = provider
        self.provider_name = provider_name

    @classmethod
    def from_env(cls) -> "RAGGenerator":
        choice = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        if choice in ("none", "extractive", "off"):
            return cls(None, "extractive")
        try:
            if choice == "ollama":
                provider = OllamaProvider()
            elif choice == "openai":
                provider = OpenAICompatProvider()
            elif choice == "hf":
                provider = HFProvider()
            else:
                raise ValueError(f"Unknown LLM_PROVIDER={choice!r}")
            if not provider.available():
                print(f"[rag] provider {choice!r} not available; using extractive fallback.")
                return cls(None, "extractive")
            return cls(provider, choice)
        except Exception as exc:
            print(f"[rag] could not initialise provider {choice!r} ({exc}); using extractive fallback.")
            return cls(None, "extractive")

    def generate(self, query: str, pois: Sequence[dict], max_items: int = 8) -> dict:
        pois = list(pois)
        prompt = build_prompt(query, pois, max_items=max_items)
        used_fallback = False
        error = None
        if self.provider is not None:
            try:
                answer = self.provider.generate(prompt)
            except Exception as exc:
                error = str(exc)
                answer = _extractive_answer(query, pois, max_items=max_items)
                used_fallback = True
        else:
            answer = _extractive_answer(query, pois, max_items=max_items)
            used_fallback = True
        return {
            "answer": answer,
            "provider": self.provider_name,
            "used_fallback": used_fallback,
            "error": error,
            "context_ids": [p["poi_id"] for p in pois[:max_items]],
            "prompt": prompt,
        }


# ---------------------------------------------------------------------------
# Simple faithfulness check
# ---------------------------------------------------------------------------
def check_faithfulness(
    answer: str,
    retrieved_pois: Sequence[dict],
    all_titles: Sequence[str],
    min_title_len: int = 8,
) -> dict:
    """
    Heuristic: a POI title mentioned in the answer is a hallucination if it is
    not among the retrieved titles (and is not contained in a retrieved title).
    Titles shorter than ``min_title_len`` are ignored to avoid generic matches.
    """
    answer_norm = _normalise(answer)
    retrieved = [p["title"] for p in retrieved_pois]
    retrieved_norm = [_normalise(t) for t in retrieved]
    mentioned = []
    hallucinated = []
    for title in all_titles:
        title_norm = _normalise(title)
        if len(title_norm) < min_title_len:
            continue
        if title_norm not in answer_norm:
            continue
        mentioned.append(title)
        covered = any(
            (title_norm in ret) or (ret in title_norm)
            for ret in retrieved_norm
            if ret
        )
        if not covered:
            hallucinated.append(title)
    retrieved_mentioned = [
        t for t, tn in zip(retrieved, retrieved_norm) if tn and tn in answer_norm
    ]
    return {
        "faithful": len(hallucinated) == 0,
        "mentioned_titles": sorted(set(mentioned)),
        "retrieved_titles_mentioned": sorted(set(retrieved_mentioned)),
        "hallucinated_titles": sorted(set(hallucinated)),
        "n_hallucinated": len(set(hallucinated)),
    }
