"""
Lexical retrieval with BM25 (rank_bm25.BM25Okapi).

The index is built over ``title + description``.  Tokenisation is deliberately
simple and dependency-free: lowercase, strip accents, keep alphanumeric tokens
(including numbers), and remove a small Spanish/English stopword list.

The spatial filter is applied by the caller: pass only eligible POIs to
``BM25Retriever`` (E5/E6), or the full collection for E2 (no spatial filter).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Optional, Sequence

from rank_bm25 import BM25Okapi

from . import config
from .data_loader import poi_text

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small bilingual stopword list.  Kept intentionally short so that content
# words in Spanish POI descriptions are not discarded.
STOPWORDS = {
    "a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos",
    "and", "are", "as", "at", "be", "by", "can", "could", "de", "del",
    "do", "does", "el", "en", "es", "esta", "este", "esto", "for", "from",
    "has", "have", "i", "if", "in", "is", "it", "la", "las", "le", "les",
    "list", "lo", "los", "me", "my", "no", "not", "of", "o", "on", "or",
    "para", "pero", "please", "por", "que", "se", "show", "some", "su",
    "the", "to", "un", "una", "uno", "unos", "unas", "what", "where",
    "which", "with", "y", "you",
}

# Domain stopwords tested on the dev split only (generic geographic/boilerplate words).
DOMAIN_STOPWORDS = {
    "madrid", "place", "places", "lugar", "lugares", "site", "sites",
    "sitio", "sitios", "city", "ciudad", "spain", "espana", "today", "hoy",
}

# Deterministic EN->ES dictionary for BM25 query-translation variant (no paid API).
EN_TO_ES_DICT = {
    "museum": "museo", "museums": "museos",
    "art": "arte", "famous": "famoso", "painting": "pintura", "paintings": "pinturas",
    "restaurant": "restaurante", "restaurants": "restaurantes",
    "food": "comida", "traditional": "tradicional", "spanish": "espanola",
    "eat": "comer", "tapas": "tapas", "market": "mercado", "markets": "mercados",
    "park": "parque", "parks": "parques", "garden": "jardin", "gardens": "jardines",
    "outdoors": "aire libre", "outdoor": "aire libre", "relax": "relajarse",
    "hotel": "hotel", "hotels": "hoteles", "stay": "alojarse", "overnight": "alojamiento",
    "church": "iglesia", "churches": "iglesias", "cathedral": "catedral", "cathedrals": "catedrales",
    "theater": "teatro", "theaters": "teatros", "cinema": "cine", "cinemas": "cines",
    "hospital": "hospital", "hospitals": "hospitales", "clinic": "clinica", "clinics": "clinicas",
    "university": "universidad", "universities": "universidades", "school": "escuela", "schools": "escuelas",
    "nightlife": "vida nocturna", "club": "discoteca", "clubs": "discotecas", "bar": "bar", "bars": "bares",
    "football": "futbol", "match": "partido", "stadium": "estadio", "sports": "deporte",
    "history": "historia", "historical": "historico", "landmark": "monumento", "landmarks": "monumentos",
    "free": "gratis gratuito", "charge": "coste", "price": "precio",
    "near": "cerca", "close": "cerca", "within": "cerca",
    "quiet": "tranquilo", "crowded": "lleno", "occupancy": "ocupacion", "capacity": "capacidad",
}


def strip_accents(text: str) -> str:
    """'Bernabéu' -> 'bernabeu' so lexical matching is accent-insensitive."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def translate_en_to_es(query: str) -> str:
    """Expand/translate English query tokens to Spanish equivalents via EN_TO_ES_DICT."""
    norm = strip_accents((query or "").lower())
    tokens = _TOKEN_RE.findall(norm)
    out: List[str] = []
    for tok in tokens:
        if tok in EN_TO_ES_DICT:
            out.extend(EN_TO_ES_DICT[tok].split())
        else:
            out.append(tok)
    return " ".join(out)


def tokenize(text: str, use_domain_stopwords: bool = False) -> List[str]:
    """Lowercase, accent-strip, tokenise and drop stopwords."""
    text = strip_accents((text or "").lower())
    tokens = _TOKEN_RE.findall(text)
    sw = STOPWORDS | DOMAIN_STOPWORDS if use_domain_stopwords else STOPWORDS
    return [tok for tok in tokens if tok not in sw and len(tok) > 1]


class BM25Retriever:
    """A thin wrapper around rank_bm25 with stable tie-breaking."""

    def __init__(
        self,
        pois: Sequence[dict],
        k1: float = config.BM25_K1,
        b: float = config.BM25_B,
        use_domain_stopwords: bool = False,
    ):
        self.pois = list(pois)
        self.ids = [p["poi_id"] for p in self.pois]
        self.texts = [poi_text(p) for p in self.pois]
        self.use_domain_stopwords = use_domain_stopwords
        self.tokens = [
            tokenize(t, use_domain_stopwords=use_domain_stopwords) or ["__empty__"]
            for t in self.texts
        ]
        self.k1 = k1
        self.b = b
        self.bm25 = BM25Okapi(self.tokens, k1=k1, b=b) if self.tokens else None

    def __len__(self) -> int:
        return len(self.ids)

    def scores(self, query: str) -> List[float]:
        """BM25 score for every document, in the retriever's corpus order."""
        if self.bm25 is None:
            return []
        q_tokens = tokenize(query, use_domain_stopwords=self.use_domain_stopwords)
        return [float(s) for s in self.bm25.get_scores(q_tokens)]

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        eligible_ids: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """
        Return ranked POI ids (highest BM25 score first).

        ``eligible_ids`` is an optional extra mask; in the main pipeline the
        retriever is already built on the eligible corpus, so it is not needed.
        """
        if self.bm25 is None:
            return []
        scores = self.scores(query)
        allowed = set(eligible_ids) if eligible_ids is not None else None
        order = sorted(
            range(len(self.ids)),
            key=lambda i: (-scores[i], self.ids[i]),
        )
        ranked = [self.ids[i] for i in order if allowed is None or self.ids[i] in allowed]
        return ranked[:top_k] if top_k is not None else ranked
