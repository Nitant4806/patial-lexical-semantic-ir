"""
Bilingual evaluation query set: specifications, pooling and relevance labels.

Design (see README/report for the full rationale):

* The paper's 12 questions are kept in their own ``paper12`` group and use the
  released ground truth.  They are reported separately from our queries.
* Attribute-filter queries are labelled EXACTLY from POI fields.
* Exact-name queries use the named POI (and exact title variants) as relevant.
* Category / paraphrase / spatial-phrase queries are labelled by POOLING the
  top-20 results of E2-E6 (union) and judging only those candidates.  The
  preferred judge is a local LLM; if none is available a documented
  deterministic surrogate is used and ``llm_assisted=false`` is recorded.
* Every query is written in English and Spanish with its own location+radius.
"""

from __future__ import annotations

import csv
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import config, data_loader
from .adjudicator import get_adjudicator
from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever, get_dense_backend
from .fusion import reciprocal_rank_fusion
from .spatial import filter_by_radius, haversine_km


# ---------------------------------------------------------------------------
# Documented concept lexicons (Spanish terms; POI text is Spanish)
# ---------------------------------------------------------------------------
CONCEPTS: Dict[str, List[str]] = {
    "museums": ["museo", "pinacoteca", "galeria de arte", "coleccion de arte", "exposicion"],
    "restaurants": ["restaurante", "cocina", "gastronom", "tapas", "comida", "churreria", "tasca"],
    "parks": ["parque", "jardin", "zona verde", "arboleda", "paseo"],
    "hotels": ["hotel", "hostal", "alojamiento", "posada", "apartamento turistico"],
    "churches": ["iglesia", "catedral", "basilica", "capilla", "convento", "parroquia"],
    "theaters": ["teatro", "cine", "sala de espectaculos", "opera", "escenario"],
    "hospitals": ["hospital", "clinica", "centro de salud", "sanitario", "urgencias"],
    "universities": ["universidad", "colegio", "escuela", "facultad", "campus"],
    "markets": ["mercado", "plaza de abastos", "mercado de abastos"],
    "nightlife": ["discoteca", "pub", "bar", "coctel", "vida nocturna", "club nocturno"],
    "art": ["museo", "arte", "galeria", "pinacoteca", "exposicion", "escultura", "pintura"],
    "outdoor": ["parque", "jardin", "aire libre", "zona verde", "paseo", "arboleda"],
    "spanish_food": ["restaurante", "tapas", "tasca", "cocina espanola", "paella", "jamon", "churreria", "churros", "mercado"],
    "stay": ["hotel", "hostal", "alojamiento", "posada"],
    "football": ["estadio", "futbol", "campo de futbol", "equipo"],
    "history": ["museo", "monumento", "palacio", "historico", "historia", "patrimonio", "ruinas"],
}

PAPER_ES = {
    "Q001": "¿Podrías recomendarme los monumentos o lugares más interesantes de Madrid?",
    "Q002": "Por favor, muéstrame una lista de los 5 sitios más relevantes de Madrid.",
    "Q003": "Por favor, infórmame de todos los lugares que puedo visitar hoy en Madrid con un coste entre 10€ y 20€.",
    "Q004": "Por favor, muéstrame algunos lugares de interés que sean gratuitos.",
    "Q005": "Por favor, enumera algunos lugares relacionados con el deporte.",
    "Q006": "¿Conoces el Museo del Prado?",
    "Q007": "¿Podrías decirme si la entrada al Museo del Prado es gratuita?",
    "Q008": "¿Puedes decirme si el Museo del Prado está lleno ahora mismo?",
    "Q009": "¿Podrías mostrarme lugares con una ocupación inferior a 50 personas y una relevancia de 1?",
    "Q010": "¿Podrías mostrarme lugares con una ocupación no inferior a 50 personas y una relevancia distinta de 1?",
    "Q011": "¿Podrías mostrarme lugares con una ocupación inferior a 50 personas o una relevancia de 1?",
    "Q012": "¿Podrías mostrarme lugares ocupados por no menos de 50 personas o con una relevancia distinta de 1?",
}

EXACT_NAMES = [
    ("urn:ngsi-ld:PoI:5", "Museo del Prado"),
    ("urn:ngsi-ld:PoI:458", "Museo Reina Sofía"),
    ("urn:ngsi-ld:PoI:537", "Parque del Retiro"),
    ("urn:ngsi-ld:PoI:812", "Palacio Real de Madrid"),
    ("urn:ngsi-ld:PoI:768", "Plaza Mayor"),
    ("urn:ngsi-ld:PoI:92", "Puerta del Sol"),
    ("urn:ngsi-ld:PoI:722", "Estadio Santiago Bernabéu"),
    ("urn:ngsi-ld:PoI:918", "Mercado de San Miguel"),
    ("urn:ngsi-ld:PoI:476", "Biblioteca Nacional de España"),
    ("urn:ngsi-ld:PoI:500", "Museo Thyssen-Bornemisza"),
]

CATEGORY_QUERIES = [
    ("museums", "Show me museums in Madrid.", "Muéstrame museos en Madrid.", "museums"),
    ("restaurants", "Find restaurants in Madrid.", "Encuentra restaurantes en Madrid.", "restaurants"),
    ("parks", "Show me parks and gardens in Madrid.", "Muéstrame parques y jardines en Madrid.", "parks"),
    ("hotels", "I am looking for hotels in Madrid.", "Busco hoteles en Madrid.", "hotels"),
    ("churches", "Show me churches and cathedrals in Madrid.", "Muéstrame iglesias y catedrales en Madrid.", "churches"),
    ("theaters", "Find theaters and cinemas in Madrid.", "Encuentra teatros y cines en Madrid.", "theaters"),
    ("hospitals", "Show me hospitals and clinics in Madrid.", "Muéstrame hospitales y clínicas en Madrid.", "hospitals"),
    ("universities", "Find universities and schools in Madrid.", "Encuentra universidades y escuelas en Madrid.", "universities"),
    ("markets", "Show me food markets in Madrid.", "Muéstrame mercados de comida en Madrid.", "markets"),
    ("nightlife", "Find nightlife and clubs in Madrid.", "Encuentra vida nocturna y discotecas en Madrid.", "nightlife"),
]

PARAPHRASE_QUERIES = [
    ("art", "Where can I see famous art in Madrid?", "¿Dónde puedo ver arte famoso en Madrid?", "art"),
    ("outdoor", "I want to relax outdoors in Madrid.", "Quiero relajarme al aire libre en Madrid.", "outdoor"),
    ("spanish_food", "Where can I eat traditional Spanish food?", "¿Dónde puedo comer comida tradicional española?", "spanish_food"),
    ("stay", "I need a place to stay overnight in Madrid.", "Necesito un lugar donde alojarme en Madrid.", "stay"),
    ("football", "Where can I watch a football match in Madrid?", "¿Dónde puedo ver un partido de fútbol en Madrid?", "football"),
    ("history", "I want to learn about the history of Madrid.", "Quiero aprender sobre la historia de Madrid.", "history"),
]

ATTRIBUTE_QUERIES = [
    ("free", "Show me places that are free of charge.", "Muéstrame lugares gratuitos.", "free"),
    ("price_10_20", "Show me places with a price between 10 and 20 euros.", "Muéstrame lugares con un precio entre 10 y 20 euros.", "price_10_20"),
    ("occupancy_lt50_rel1", "Show me places with occupancy below 50 people and relevance 1.", "Muéstrame lugares con ocupación inferior a 50 personas y relevancia 1.", "occupancy_lt50_rel1"),
    ("occupancy_ge50_rel_not1", "Show me places with occupancy at least 50 and relevance not equal to 1.", "Muéstrame lugares con ocupación de al menos 50 y relevancia distinta de 1.", "occupancy_ge50_rel_not1"),
    ("rel_eq1", "Show me the most relevant places (relevance level 1).", "Muéstrame los lugares más relevantes (nivel de relevancia 1).", "rel_eq1"),
    ("rel_eq2", "Show me places with relevance level 2.", "Muéstrame lugares con nivel de relevancia 2.", "rel_eq2"),
    ("capacity_gt1000", "Show me large places with capacity above 1000 people.", "Muéstrame lugares grandes con capacidad superior a 1000 personas.", "capacity_gt1000"),
]

SPATIAL_QUERIES = [
    ("museums_near_prado_1km", "Show me museums within 1 km of the Museo del Prado.", "Muéstrame museos a menos de 1 km del Museo del Prado.", "urn:ngsi-ld:PoI:5", "museums", 1.0),
    ("restaurants_near_prado_3km", "Find restaurants within 3 km of the Museo del Prado.", "Encuentra restaurantes a menos de 3 km del Museo del Prado.", "urn:ngsi-ld:PoI:5", "restaurants", 3.0),
    ("restaurants_near_plaza_mayor_1km", "Find restaurants within 1 km of Plaza Mayor.", "Encuentra restaurantes a menos de 1 km de la Plaza Mayor.", "urn:ngsi-ld:PoI:768", "restaurants", 1.0),
    ("churches_near_plaza_mayor_3km", "Show me churches within 3 km of Plaza Mayor.", "Muéstrame iglesias a menos de 3 km de la Plaza Mayor.", "urn:ngsi-ld:PoI:768", "churches", 3.0),
    ("parks_near_retiro_1km", "Show me parks within 1 km of Parque del Retiro.", "Muéstrame parques a menos de 1 km del Parque del Retiro.", "urn:ngsi-ld:PoI:537", "parks", 1.0),
    ("museums_near_retiro_3km", "Find museums within 3 km of Parque del Retiro.", "Encuentra museos a menos de 3 km del Parque del Retiro.", "urn:ngsi-ld:PoI:537", "museums", 3.0),
    ("hotels_near_sol_1km", "Find hotels within 1 km of Puerta del Sol.", "Encuentra hoteles a menos de 1 km de la Puerta del Sol.", "urn:ngsi-ld:PoI:92", "hotels", 1.0),
    ("theaters_near_sol_3km", "Show me theaters within 3 km of Puerta del Sol.", "Muéstrame teatros a menos de 3 km de la Puerta del Sol.", "urn:ngsi-ld:PoI:92", "theaters", 3.0),
    ("football_near_bernabeu_1km", "Find football and sports venues within 1 km of Santiago Bernabeu.", "Encuentra lugares de fútbol y deporte a menos de 1 km del Santiago Bernabéu.", "urn:ngsi-ld:PoI:722", "football", 1.0),
    ("restaurants_near_bernabeu_3km", "Find restaurants within 3 km of Santiago Bernabeu.", "Encuentra restaurantes a menos de 3 km del Santiago Bernabéu.", "urn:ngsi-ld:PoI:722", "restaurants", 3.0),
]


# ---------------------------------------------------------------------------
# Attribute rules (exact, field-based)
# ---------------------------------------------------------------------------
def attribute_match(poi: dict, predicate: str) -> bool:
    if predicate == "free":
        return data_loader.is_free(poi["price"])
    if predicate == "price_10_20":
        return data_loader.in_price_band(poi["price"], 10, 20)
    if predicate == "occupancy_lt50_rel1":
        return poi["occupancy"] < 50 and poi["relevance"] == 1
    if predicate == "occupancy_ge50_rel_not1":
        return poi["occupancy"] >= 50 and poi["relevance"] != 1
    if predicate == "rel_eq1":
        return poi["relevance"] == 1
    if predicate == "rel_eq2":
        return poi["relevance"] == 2
    if predicate == "capacity_gt1000":
        return poi["capacity"] > 1000
    raise ValueError(f"Unknown attribute predicate {predicate!r}")


# ---------------------------------------------------------------------------
# Spec construction
# ---------------------------------------------------------------------------
def build_specs() -> List[dict]:
    specs: List[dict] = []

    for question in data_loader.load_questions():
        qid = question["query_id"]
        specs.append(
            {
                "base_id": f"P_{qid}",
                "group": "paper12",
                "category": question["category"],
                "text_en": question["text"],
                "text_es": PAPER_ES[qid],
                "labeling": "official_ground_truth",
                "paper_qid": qid,
                "anchor_poi_id": None,
                "radius_km": config.MAIN_RADIUS_KM,
            }
        )

    for index, (poi_id, title) in enumerate(EXACT_NAMES, start=1):
        specs.append(
            {
                "base_id": f"X_EX{index:02d}",
                "group": "custom",
                "category": "named_entity",
                "text_en": f"Tell me about {title}.",
                "text_es": f"Háblame de {title}.",
                "labeling": "pooled",
                "anchor_poi_id": poi_id,
                "target_titles": [title],
                "radius_km": config.MAIN_RADIUS_KM,
            }
        )

    for index, (key, en, es, concept) in enumerate(CATEGORY_QUERIES, start=1):
        specs.append(
            {
                "base_id": f"X_CA{index:02d}",
                "group": "custom",
                "category": "category_keyword",
                "text_en": en,
                "text_es": es,
                "labeling": "pooled",
                "concept": concept,
                "anchor_poi_id": None,
                "radius_km": config.MAIN_RADIUS_KM,
                "topic": key,
            }
        )

    for index, (key, en, es, concept) in enumerate(PARAPHRASE_QUERIES, start=1):
        specs.append(
            {
                "base_id": f"X_PA{index:02d}",
                "group": "custom",
                "category": "paraphrase_intent",
                "text_en": en,
                "text_es": es,
                "labeling": "pooled",
                "concept": concept,
                "anchor_poi_id": None,
                "radius_km": config.MAIN_RADIUS_KM,
                "topic": key,
            }
        )

    for index, (key, en, es, predicate) in enumerate(ATTRIBUTE_QUERIES, start=1):
        specs.append(
            {
                "base_id": f"X_AT{index:02d}",
                "group": "custom",
                "category": "attribute_filter",
                "text_en": en,
                "text_es": es,
                "labeling": "attribute_exact",
                "attribute": predicate,
                "anchor_poi_id": None,
                "radius_km": config.MAIN_RADIUS_KM,
                "topic": key,
            }
        )

    for index, (key, en, es, anchor, concept, radius) in enumerate(SPATIAL_QUERIES, start=1):
        specs.append(
            {
                "base_id": f"X_SP{index:02d}",
                "group": "custom",
                "category": "spatial_phrase",
                "text_en": en,
                "text_es": es,
                "labeling": "pooled",
                "concept": concept,
                "anchor_poi_id": anchor,
                "radius_km": radius,
                "topic": key,
            }
        )

    return specs


def resolve_locations(specs: Sequence[dict], pois: Sequence[dict]) -> List[dict]:
    """Attach (lat, lon) to every spec; anchors fall back to the paper centre."""
    by_id = {p["poi_id"]: p for p in pois}
    resolved = []
    for spec in specs:
        item = dict(spec)
        anchor = item.get("anchor_poi_id")
        if anchor and anchor in by_id:
            item["lat"] = by_id[anchor]["lat"]
            item["lon"] = by_id[anchor]["lon"]
            item["location_source"] = f"anchor:{anchor}"
        else:
            item["lat"] = config.QUERY_LAT
            item["lon"] = config.QUERY_LON
            item["location_source"] = "paper_bbox_centre"
        resolved.append(item)
    return resolved


def expand_bilingual(specs: Sequence[dict]) -> List[dict]:
    """One row per (base query, language), sharing the base query's qrels."""
    rows = []
    for spec in specs:
        for lang, field in (("en", "text_en"), ("es", "text_es")):
            rows.append(
                {
                    "query_id": f"{spec['base_id']}_{lang}",
                    "base_id": spec["base_id"],
                    "group": spec["group"],
                    "lang": lang,
                    "text": spec[field],
                    "category": spec["category"],
                    "category_label": config.CATEGORY_LABELS.get(spec["category"], spec["category"]),
                    "labeling": spec["labeling"],
                    "topic": spec.get("topic"),
                    "anchor_poi_id": spec.get("anchor_poi_id"),
                    "lat": spec["lat"],
                    "lon": spec["lon"],
                    "radius_km": spec["radius_km"],
                    "location_source": spec["location_source"],
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Index context and pooling
# ---------------------------------------------------------------------------
class SubsetContext:
    """Retrievers for one collection, shared by pooling and experiments."""

    def __init__(self, subset: str, backend=None, allow_fallback: bool = False):
        self.subset = subset
        self.pois = data_loader.load_pois(subset)
        self.by_id = {p["poi_id"]: p for p in self.pois}
        self.backend = backend or get_dense_backend(
            config.DENSE_BACKEND, allow_fallback=allow_fallback
        )
        self.bm25 = BM25Retriever(self.pois)
        self.dense = DenseRetriever(
            self.pois, backend=self.backend, corpus_tag=f"subset_{subset}"
        )

    def eligible(self, lat: float, lon: float, radius_km: float) -> List[dict]:
        return filter_by_radius(self.pois, lat, lon, radius_km)

    def pool(self, query_texts: Sequence[str], lat: float, lon: float, radius_km: float, top_n: int = 20) -> Set[str]:
        eligible = self.eligible(lat, lon, radius_km)
        eligible_ids = [p["poi_id"] for p in eligible]
        pooled: Set[str] = set()
        for text in query_texts:
            e2 = self.bm25.search(text, top_k=top_n)
            e3 = self.dense.search(text, top_k=top_n)
            e4 = self.dense.search(text, top_k=top_n, eligible_ids=eligible_ids)
            e5 = self.bm25.search(text, top_k=top_n, eligible_ids=eligible_ids)
            e6 = reciprocal_rank_fusion([e4, e5], k=config.RRF_K, top_k=top_n)
            pooled.update(e2)
            pooled.update(e3)
            pooled.update(e4)
            pooled.update(e5)
            pooled.update(e6)
        return pooled


# ---------------------------------------------------------------------------
# Label cache
# ---------------------------------------------------------------------------
class LabelCache:
    """Append-only JSONL cache of (adjudicator, subset, base_id, poi_id) -> graded int label."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: Dict[str, int] = {}
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    val = row["label"]
                    self.entries[row["key"]] = int(val) if not isinstance(val, bool) else (1 if val else 0)

    def get(self, key: str) -> Optional[int]:
        return self.entries.get(key)

    def set(self, key: str, label: int, meta: dict) -> None:
        if key in self.entries:
            return
        self.entries[key] = int(label)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "label": int(label), **meta}, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def _title_variants(poi: dict) -> List[str]:
    return [poi.get("title", "")]


def label_pool(
    spec: dict,
    pooled_ids: Iterable[str],
    context: SubsetContext,
    adjudicator,
    cache: LabelCache,
    subset: str,
    max_relevant: int = 15,
) -> Tuple[Dict[str, int], List[dict], dict]:
    """Judge pooled candidates for one base query; return graded {poi_id: grade}, pool rows, and metadata."""
    query_en = spec["text_en"]
    pois = [context.by_id[pid] for pid in pooled_ids if pid in context.by_id]

    # Spatial-phrase labels strictly require being inside the requested radius.
    if spec["category"] == "spatial_phrase":
        pois = [
            p for p in pois
            if haversine_km(spec["lat"], spec["lon"], p["lat"], p["lon"]) <= spec["radius_km"] + 1e-12
        ]

    items = []
    for poi in pois:
        items.append({
            "query": query_en,
            "poi": poi,
            "category": spec["category"],
            "concept": spec.get("concept"),
            "target_titles": spec.get("target_titles", []),
        })

    labels: List[int] = []
    pending_items = []
    for item in items:
        key = f"{adjudicator.name}|{subset}|{spec['base_id']}|{item['poi']['poi_id']}"
        cached = cache.get(key)
        if cached is None:
            pending_items.append(item)
            labels.append(0)
        else:
            labels.append(int(cached))

    if pending_items:
        new_labels = adjudicator.label_many(pending_items)
        pending_pos = 0
        for index, item in enumerate(items):
            key = f"{adjudicator.name}|{subset}|{spec['base_id']}|{item['poi']['poi_id']}"
            if cache.get(key) is None:
                raw_lbl = new_labels[pending_pos]
                label = int(raw_lbl) if not isinstance(raw_lbl, bool) else (2 if raw_lbl else 0)
                pending_pos += 1
                cache.set(
                    key,
                    label,
                    {
                        "subset": subset,
                        "base_id": spec["base_id"],
                        "poi_id": item["poi"]["poi_id"],
                        "adjudicator": adjudicator.name,
                        "llm_assisted": adjudicator.llm_assisted,
                        "circular_dense_used": getattr(adjudicator, "circular_dense_used", False),
                    },
                )
                labels[index] = label

    graded: Dict[str, int] = {}
    pool_rows: List[dict] = []
    for item, grade in zip(items, labels):
        poi = item["poi"]
        dist = haversine_km(spec["lat"], spec["lon"], poi["lat"], poi["lon"])
        if grade > 0:
            graded[poi["poi_id"]] = int(grade)
        if spec["category"] in ("category_keyword", "paraphrase_intent", "spatial_phrase"):
            pool_rows.append({
                "base_id": spec["base_id"],
                "query_en": spec["text_en"],
                "query_es": spec["text_es"],
                "category": spec["category"],
                "radius_km": spec["radius_km"],
                "poi_id": poi["poi_id"],
                "title": poi["title"],
                "description": poi["description"][:180],
                "distance_km": round(dist, 3),
                "auto_grade": int(grade),
                "manual_grade": "",
                "notes": "",
            })

    # Exact-name: the named POI is always clearly relevant (grade 2) if in subset.
    if spec["category"] == "named_entity":
        anchor = spec.get("anchor_poi_id")
        if anchor and anchor in context.by_id:
            graded[anchor] = 2

    # Cap relevant POIs per pooled query to avoid overly lenient qrels.
    if spec["category"] in ("category_keyword", "paraphrase_intent", "spatial_phrase") and len(graded) > max_relevant:
        ordered = sorted(
            graded.items(),
            key=lambda kv: (-kv[1], haversine_km(spec["lat"], spec["lon"], context.by_id[kv[0]]["lat"], context.by_id[kv[0]]["lon"]), kv[0]),
        )
        graded = dict(ordered[:max_relevant])

    meta = {
        "base_id": spec["base_id"],
        "subset": subset,
        "category": spec["category"],
        "n_pooled": len(items),
        "n_relevant": len(graded),
        "adjudicator": adjudicator.name,
        "llm_assisted": bool(adjudicator.llm_assisted),
        "circular_dense_used": getattr(adjudicator, "circular_dense_used", False),
        "labeling": spec["labeling"],
    }
    return graded, pool_rows, meta


def build_queries(
    subsets: Sequence[str] = ("650",),
    adjudicator=None,
    top_n: int = 10,
    cache_path: Optional[Path] = None,
    write: bool = True,
) -> dict:
    """Build the full bilingual query set and graded qrels for each subset."""
    config.set_seed()
    if adjudicator is None:
        adjudicator = get_adjudicator(config.ADJUDICATOR, concept_terms=CONCEPTS)
    cache = LabelCache(cache_path or (config.PROCESSED_DIR / "label_cache.jsonl"))
    reference_pois = data_loader.load_pois("650")
    specs = resolve_locations(build_specs(), reference_pois)
    query_rows = expand_bilingual(specs)

    report = {
        "adjudicator": getattr(adjudicator, "name", "unknown"),
        "llm_assisted": bool(getattr(adjudicator, "llm_assisted", False)),
        "circular_dense_used": getattr(adjudicator, "circular_dense_used", False),
        "n_base_queries": len(specs),
        "n_evaluated_queries": len(query_rows),
        "subsets": {},
        "base_queries": [],
    }

    # Pooling/labelling is done once on a reference collection (650 by default).
    # Smaller collections inherit the intersection; the optional 1088 run does
    # the same, so extra 1088-only POIs are treated as non-relevant (documented).
    label_subset = "650" if "650" in subsets else list(subsets)[0]
    qrels_by_subset: Dict[str, Dict[str, Dict[str, int]]] = {}
    reference_qrels: Dict[str, Dict[str, int]] = {}
    manual_pool_rows: List[dict] = []

    ordered_subsets = [label_subset] + [s for s in subsets if s != label_subset]
    for subset in ordered_subsets:
        context = SubsetContext(subset, allow_fallback=False)
        subset_ids = {p["poi_id"] for p in context.pois}
        if subset in config.SUBSET_NAMES:
            official = data_loader.load_official_qrels(subset)
        else:
            official = data_loader.derive_full_qrels(
                context.pois, data_loader.load_official_qrels("650")
            )
        qrels: Dict[str, Dict[str, int]] = {}
        base_meta = []
        for spec in specs:
            base_id = spec["base_id"]
            if spec["labeling"] == "official_ground_truth":
                relevant = {pid: 1 for pid in official[spec["paper_qid"]]}
                meta = {
                    "base_id": base_id,
                    "subset": subset,
                    "category": spec["category"],
                    "n_pooled": None,
                    "n_relevant": len(relevant),
                    "adjudicator": "official_ground_truth",
                    "llm_assisted": False,
                    "circular_dense_used": False,
                    "labeling": spec["labeling"],
                }
            elif spec["labeling"] == "attribute_exact":
                relevant = {
                    p["poi_id"]: 1 for p in context.pois if attribute_match(p, spec["attribute"])
                }
                meta = {
                    "base_id": base_id,
                    "subset": subset,
                    "category": spec["category"],
                    "n_pooled": len(context.pois),
                    "n_relevant": len(relevant),
                    "adjudicator": "attribute_exact",
                    "llm_assisted": False,
                    "circular_dense_used": False,
                    "labeling": spec["labeling"],
                }
            elif subset == label_subset:
                pooled = context.pool(
                    [spec["text_en"], spec["text_es"]],
                    spec["lat"],
                    spec["lon"],
                    spec["radius_km"],
                    top_n=top_n,
                )
                relevant, pool_rows, meta = label_pool(spec, pooled, context, adjudicator, cache, subset)
                manual_pool_rows.extend(pool_rows)
            else:
                relevant = {
                    pid: grade for pid, grade in reference_qrels.get(base_id, {}).items() if pid in subset_ids
                }
                meta = {
                    "base_id": base_id,
                    "subset": subset,
                    "category": spec["category"],
                    "n_pooled": None,
                    "n_relevant": len(relevant),
                    "adjudicator": f"inherited_from_{label_subset}",
                    "llm_assisted": bool(getattr(adjudicator, "llm_assisted", False)),
                    "circular_dense_used": getattr(adjudicator, "circular_dense_used", False),
                    "labeling": spec["labeling"],
                }
            for lang in ("en", "es"):
                qrels[f"{base_id}_{lang}"] = dict(relevant)
            base_meta.append(meta)
            if subset == label_subset:
                reference_qrels[base_id] = dict(relevant)
        qrels_by_subset[subset] = qrels
        report["subsets"][subset] = {
            "n_queries": len(qrels),
            "n_relevant_total": sum(len(v) for v in qrels.values()),
            "n_zero_relevant": sum(1 for v in qrels.values() if not v),
            "label_source": "pooled_on_this_subset" if subset == label_subset else f"inherited_from_{label_subset}",
            "per_base": base_meta,
        }

    if write:
        _write_outputs(query_rows, qrels_by_subset, specs, report, manual_pool_rows)
    return {"queries": query_rows, "qrels": qrels_by_subset, "report": report, "specs": specs}


def _write_qrels(path: Path, qrels: Dict[str, Dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("query_id\tpoi_id\trelevance\n")
        for qid in sorted(qrels):
            for poi_id in sorted(qrels[qid]):
                grade = int(qrels[qid][poi_id])
                if grade > 0:
                    handle.write(f"{qid}\t{poi_id}\t{grade}\n")


def _write_outputs(query_rows, qrels_by_subset, specs, report, manual_pool_rows=None) -> None:
    with open(config.PROCESSED_DIR / "queries.jsonl", "w", encoding="utf-8") as handle:
        for row in query_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 650 is the reference collection for qrels.tsv (documented in README).
    reference = "650" if "650" in qrels_by_subset else sorted(qrels_by_subset)[0]
    _write_qrels(config.PROCESSED_DIR / "qrels.tsv", qrels_by_subset[reference])
    for subset, qrels in qrels_by_subset.items():
        _write_qrels(config.PROCESSED_DIR / f"qrels_eval_{subset}.tsv", qrels)

    if manual_pool_rows:
        pool_path = config.PROCESSED_DIR / "pooled_for_manual_labeling.csv"
        with open(pool_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manual_pool_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manual_pool_rows)

    with open(config.PROCESSED_DIR / "eval_query_locations.json", "w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "query_id": row["query_id"],
                    "base_id": row["base_id"],
                    "lat": row["lat"],
                    "lon": row["lon"],
                    "radius_km": row["radius_km"],
                    "location_source": row["location_source"],
                }
                for row in query_rows
            ],
            handle,
            ensure_ascii=False,
            indent=2,
        )

    _write_spotcheck(query_rows, qrels_by_subset, reference, specs)

    report["reference_subset_for_qrels_tsv"] = reference
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "query_labeling_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


def _write_spotcheck(query_rows, qrels_by_subset, subset, specs, fraction: float = 0.20) -> None:
    """Export a stratified 20% sample of base queries for manual review."""
    rng = random.Random(config.RANDOM_SEED)
    by_category: Dict[str, List[dict]] = defaultdict(list)
    for spec in specs:
        by_category[spec["category"]].append(spec)
    sample = []
    for category, items in sorted(by_category.items()):
        k = max(1, int(round(len(items) * fraction)))
        sample.extend(rng.sample(items, min(k, len(items))))
    sample_ids = {s["base_id"] for s in sample}

    qrels = qrels_by_subset[subset]
    pois = {p["poi_id"]: p for p in data_loader.load_pois(subset)}
    rows = []
    for spec in specs:
        if spec["base_id"] not in sample_ids:
            continue
        positive = qrels[f"{spec['base_id']}_en"]
        # Review up to 6 positives and 4 negatives per sampled query.
        pos_ids = sorted(positive)[:6]
        neg_ids = [pid for pid in sorted(pois) if pid not in positive][:4]
        for pid in pos_ids + neg_ids:
            poi = pois.get(pid)
            if not poi:
                continue
            rows.append(
                {
                    "base_id": spec["base_id"],
                    "query_en": spec["text_en"],
                    "query_es": spec["text_es"],
                    "category": spec["category"],
                    "poi_id": pid,
                    "title": poi["title"],
                    "description": poi["description"][:160],
                    "auto_label": 1 if pid in positive else 0,
                    "review_label": "",
                    "review_notes": "",
                }
            )
    path = config.PROCESSED_DIR / "spotcheck_sample.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
