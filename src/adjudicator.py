"""
Relevance adjudication for pooled query candidates.

Labels for category / paraphrase / spatial-phrase queries are produced by
pooling the top-20 results of E2-E6 and judging ONLY those candidates.  The
preferred judge is a local LLM (Ollama or a Hugging Face causal LM).  When no
LLM is available the pipeline uses a documented deterministic surrogate and
records ``llm_assisted=false`` in every artefact -- it never claims LLM labels
it did not obtain.

Attribute-filter queries are labelled exactly from POI fields and never go
through this module.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Dict, List, Optional, Sequence

from . import config


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _prompt(item: dict) -> str:
    poi = item["poi"]
    return (
        "You are creating relevance labels for an information-retrieval benchmark "
        "about Madrid points of interest. Judge whether the POI is a correct answer "
        "to the user's query. A correct answer must match the requested category, "
        "intent or named place; nearby but unrelated places are NOT relevant.\n\n"
        f"Query: {item['query']}\n"
        f"POI title: {poi.get('title', '')}\n"
        f"POI description: {poi.get('description', '')}\n"
        f"POI relevance level: {poi.get('relevance', '')}\n"
        "Answer with exactly one word: YES or NO.\n"
    )


def _parse_yes_no(text: str) -> Optional[bool]:
    token = re.findall(r"[A-Za-z]+", (text or "").upper())
    for word in token:
        if word == "YES":
            return True
        if word == "NO":
            return False
    return None


# ---------------------------------------------------------------------------
# Independent Lexicon Adjudicator (no retrieval/embedding models used)
# ---------------------------------------------------------------------------
_PROXIMITY_PREFIXES = (
    "cercania a ",
    "cerca de ",
    "proximidad a ",
    "junto a ",
    "al lado de ",
)


def _strip_proximity_mentions(text: str, term: str) -> str:
    """Remove phrases like 'cercania a museos' so nearby-landmark mentions don't trigger category match."""
    cleaned = text
    for pref in _PROXIMITY_PREFIXES:
        cleaned = cleaned.replace(f"{pref}{term}", " ")
    return cleaned


class SurrogateAdjudicator:
    """
    Independent rule/lexicon adjudicator (NO embedding or retrieval model).

    Returns graded relevance:
        2 = clearly relevant (term in title, or >= 2 distinct lexicon terms)
        1 = partly relevant (1 lexicon term in description)
        0 = not relevant
    """

    name = "independent_lexicon_v2"
    llm_assisted = False
    circular_dense_used = False

    def __init__(self, concept_terms: Dict[str, Sequence[str]], dense_scores=None):
        self.concept_terms = {k: [_normalise(t) for t in v] for k, v in concept_terms.items()}

    @staticmethod
    def _has_term(text: str, term: str) -> bool:
        if not term:
            return False
        return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None

    def _concept_grade(self, item: dict) -> int:
        concept = item.get("concept")
        if not concept:
            return 0
        title = _normalise(item["poi"].get("title", ""))
        desc = _normalise(item["poi"].get("description", ""))
        # Exclude non-park entities (bookstores/districts) mentioning a park name
        if concept in ("parks", "outdoor") and any(
            title.startswith(p) for p in ("libreria ", "distrito ", "barrio ")
        ):
            return 0
        terms = self.concept_terms.get(concept, [])
        title_hits = sum(1 for t in terms if self._has_term(title, t))
        desc_hits = 0
        for t in terms:
            if not t:
                continue
            cleaned_desc = _strip_proximity_mentions(desc, t)
            if self._has_term(cleaned_desc, t):
                desc_hits += 1
        if title_hits >= 1 or (title_hits + desc_hits) >= 2:
            return 2
        if desc_hits >= 1:
            return 1
        return 0

    def label_one(self, item: dict) -> int:
        category = item.get("category")
        poi = item["poi"]
        title = _normalise(poi.get("title", ""))
        if category == "named_entity":
            targets = [_normalise(t) for t in item.get("target_titles", [])]
            return 2 if any(t and (t == title or t in title) for t in targets) else 0
        return self._concept_grade(item)

    def label_many(self, items: Sequence[dict]) -> List[int]:
        return [self.label_one(item) for item in items]


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
class OllamaAdjudicator:
    name = "ollama"
    llm_assisted = True

    def __init__(self, model: str = config.ADJUDICATOR_OLLAMA_MODEL, base_url: Optional[str] = None):
        self.model = model
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

    @staticmethod
    def available() -> bool:
        try:
            import requests

            response = requests.get("http://localhost:11434/api/tags", timeout=3)
            return response.status_code == 200
        except Exception:
            return False

    def label_many(self, items: Sequence[dict]) -> List[bool]:
        import requests

        labels: List[bool] = []
        for item in items:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": _prompt(item),
                    "stream": False,
                    "options": {"temperature": 0, "seed": config.RANDOM_SEED, "num_predict": 4},
                },
                timeout=120,
            )
            response.raise_for_status()
            parsed = _parse_yes_no(response.json().get("response", ""))
            labels.append(bool(parsed))
        return labels


# ---------------------------------------------------------------------------
# Hugging Face causal LM
# ---------------------------------------------------------------------------
class HFAdjudicator:
    name = "hf"
    llm_assisted = True

    def __init__(self, model_name: str = config.ADJUDICATOR_HF_MODEL, batch_size: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, device_map=None
        )
        self.model.eval()

    def _format(self, item: dict) -> str:
        prompt = _prompt(item)
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def label_many(self, items: Sequence[dict]) -> List[bool]:
        import torch

        prompts = [self._format(item) for item in items]
        labels: List[bool] = []
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start : start + self.batch_size]
            enc = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=768
            )
            with torch.no_grad():
                output = self.model.generate(
                    **enc,
                    max_new_tokens=4,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            generated = output[:, enc["input_ids"].shape[1] :]
            texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for text in texts:
                parsed = _parse_yes_no(text)
                labels.append(bool(parsed))
        return labels


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def get_adjudicator(
    prefer: str = config.ADJUDICATOR,
    concept_terms: Optional[Dict[str, Sequence[str]]] = None,
    dense_scores=None,
    allow_surrogate: bool = True,
):
    """
    Return an adjudicator and record whether it is genuinely LLM-assisted.

    ``prefer`` is one of: auto, ollama, hf, surrogate, none.
    """
    prefer = (prefer or "auto").lower()
    concept_terms = concept_terms or {}

    def surrogate():
        return SurrogateAdjudicator(concept_terms, dense_scores=dense_scores)

    if prefer in ("surrogate", "none", "rules"):
        return surrogate()
    if prefer == "ollama":
        if OllamaAdjudicator.available():
            return OllamaAdjudicator()
        if allow_surrogate:
            print("[adjudicator] Ollama not available; using deterministic surrogate (llm_assisted=false).")
            return surrogate()
        raise RuntimeError("Ollama is not available and surrogate labelling is disabled.")
    if prefer == "hf":
        try:
            return HFAdjudicator()
        except Exception as exc:
            if allow_surrogate:
                print(f"[adjudicator] HF model unavailable ({exc}); using deterministic surrogate (llm_assisted=false).")
                return surrogate()
            raise
    if prefer == "auto":
        if OllamaAdjudicator.available():
            return OllamaAdjudicator()
        try:
            return HFAdjudicator()
        except Exception as exc:
            if allow_surrogate:
                print(f"[adjudicator] No local LLM available ({exc}); using deterministic surrogate (llm_assisted=false).")
                return surrogate()
            raise
    raise ValueError(f"Unknown adjudicator {prefer!r}")
