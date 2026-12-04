"""
Data loading, normalisation and qrels construction.

Primary source (paper's own artifact, reference 12 / Zenodo record 20889037):
    data/raw/paper/poi_10.json
    data/raw/paper/poi_100.json
    data/raw/paper/poi_650.json
    data/raw/paper/questions_pois.json
    data/raw/paper/ground_truth/poi_{subset}_{QN}_ground_truth.json

The released ground truth is NOT a TREC qrels file.  Each file is a JSON
object with a binary ``answer_ids`` list.  We convert it to
``(query_id, poi_id, relevance=1)`` triples and document every assumption.

The full 1,088-POI collection (GitHub mirror) is used only for the optional
full-collection run.  It is a verified superset of the three Zenodo subsets
with identical records (same id/title/relevance/coordinates).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

from . import config

QIDS = [f"Q{i:03d}" for i in range(1, 13)]

# Questions whose labels can be reproduced exactly from POI attributes.
STRUCTURED_QIDS = ["Q003", "Q004", "Q009", "Q010", "Q011", "Q012"]
# Questions with official hand labels (single named entity / curated sports list).
OFFICIAL_ONLY_QIDS = ["Q005", "Q006", "Q007", "Q008"]
# Q001 = whole region, Q002 = all relevance-1 POIs (verified below).


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def _value(raw: dict, key: str, default=None):
    """Read either a flat value or an NGSI-LD ``{"type":..., "value":...}``."""
    value = raw.get(key, default)
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_poi(raw: dict, source: str = "paper") -> dict:
    """Return one flat, consistent POI record."""
    location = _value(raw, "location") or {}
    coords = location.get("coordinates", [None, None])
    lon, lat = float(coords[0]), float(coords[1])
    title = str(_value(raw, "title", "") or "").strip()
    description = str(_value(raw, "description", "") or "").strip()
    price = str(_value(raw, "price", "") or "").strip()
    return {
        "poi_id": str(raw["id"]),
        "title": title,
        "description": description,
        "relevance": _as_int(_value(raw, "relevance", 0)),
        "lat": lat,
        "lon": lon,
        "price": price,
        "capacity": _as_int(_value(raw, "capacity", 0)),
        "occupancy": _as_int(_value(raw, "occupancy", 0)),
        "source": source,
        "text": f"{title}. {description}".strip(),
    }


def poi_text(poi: dict) -> str:
    """Text indexed by BM25 and the dense encoder (title + description)."""
    return poi.get("text") or f"{poi.get('title', '')}. {poi.get('description', '')}".strip()


def first_number(text: str):
    """First number in a price string (e.g. '60-80€' -> 60.0)."""
    match = re.search(r"\d+(?:[.,]\d+)?", text or "")
    if not match:
        return None
    return float(match.group().replace(",", "."))


def is_free(price: str) -> bool:
    """Free-of-charge rule validated to reproduce the official Q004 labels."""
    return first_number(price) == 0.0


def in_price_band(price: str, low: float = 10.0, high: float = 20.0) -> bool:
    """Q003 rule: first number of the price is in [low, high] (validated)."""
    value = first_number(price)
    return value is not None and low <= value <= high


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_pois(subset: str) -> List[dict]:
    """Load and normalise one collection: '10', '100', '650' or '1088'."""
    if subset in config.SUBSET_FILES:
        path = config.SUBSET_FILES[subset]
        source = f"zenodo_poi_{subset}"
    elif subset in (config.FULL_NAME, "full"):
        path = config.FULL_POI_FILE
        source = "github_full_1088"
        subset = config.FULL_NAME
    else:
        raise ValueError(f"Unknown subset {subset!r}; choose {config.SUBSET_NAMES + [config.FULL_NAME]}")

    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    pois = [normalize_poi(item, source=source) for item in raw]
    ids = [p["poi_id"] for p in pois]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate POI ids in {path}")
    if not all(p["title"] for p in pois):
        raise ValueError(f"Missing title in {path}")
    return pois


def load_questions() -> List[dict]:
    """Load the 12 official tourism questions with our category mapping."""
    with open(config.QUESTIONS_FILE, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    questions = []
    for item in raw:
        qid = item["QN"]
        questions.append(
            {
                "query_id": qid,
                "text": item["question"],
                "dataset_required": item.get("dataset_required", "poi"),
                "category": config.QUERY_CATEGORIES.get(qid, "category_keyword"),
                "category_label": config.CATEGORY_LABELS.get(
                    config.QUERY_CATEGORIES.get(qid, "category_keyword"), "Category / keyword"
                ),
            }
        )
    if len(questions) != 12:
        raise ValueError(f"Expected 12 official questions, found {len(questions)}")
    return questions


def load_official_qrels(subset: str) -> Dict[str, Set[str]]:
    """Load the released binary ground truth for one paper subset."""
    qrels: Dict[str, Set[str]] = {}
    for qid in QIDS:
        path = config.GT_DIR / f"poi_{subset}_{qid}_ground_truth.json"
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        ids = [str(x) for x in (payload.get("answer_ids") or [])]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate ids in {path}")
        declared = payload.get("answer_count")
        if declared is not None and int(declared) != len(set(ids)):
            raise ValueError(f"answer_count mismatch in {path}: {declared} vs {len(set(ids))}")
        qrels[qid] = set(ids)
    return qrels


def query_location() -> dict:
    """The paper's fixed Madrid region expressed as (lat, lon, radius)."""
    return {
        "lat": config.QUERY_LAT,
        "lon": config.QUERY_LON,
        "radius_km": config.MAIN_RADIUS_KM,
        "default_radius_km": config.DEFAULT_RADIUS_KM,
        "paper_bbox": list(config.PAPER_BBOX),
        "note": (
            "The released data has no per-query user location. The paper uses one "
            "fixed bounding box; we use its centre and a 10 km radius for the main "
            "runs so that the whole box is covered (max corner distance ~8.35 km)."
        ),
    }


# ---------------------------------------------------------------------------
# Ground-truth derivation / validation
# ---------------------------------------------------------------------------
def derive_structured_relevant(pois: Sequence[dict], qid: str) -> Set[str]:
    """Recompute attribute-based labels (validated against official Q003/Q004/Q009-Q012)."""
    if qid == "Q001":
        return {p["poi_id"] for p in pois}
    if qid == "Q002":
        return {p["poi_id"] for p in pois if p["relevance"] == 1}
    if qid == "Q003":
        return {p["poi_id"] for p in pois if in_price_band(p["price"], 10, 20)}
    if qid == "Q004":
        return {p["poi_id"] for p in pois if is_free(p["price"])}
    if qid == "Q009":
        return {p["poi_id"] for p in pois if p["occupancy"] < 50 and p["relevance"] == 1}
    if qid == "Q010":
        return {p["poi_id"] for p in pois if p["occupancy"] >= 50 and p["relevance"] != 1}
    if qid == "Q011":
        return {p["poi_id"] for p in pois if p["occupancy"] < 50 or p["relevance"] == 1}
    if qid == "Q012":
        return {p["poi_id"] for p in pois if p["occupancy"] >= 50 or p["relevance"] != 1}
    raise ValueError(f"{qid} is not an attribute-only question")


def validate_official_against_attributes(subset: str) -> dict:
    """Compare recomputed labels with the official ones for auditability."""
    pois = load_pois(subset)
    official = load_official_qrels(subset)
    report = {}
    for qid in QIDS:
        if qid in STRUCTURED_QIDS:
            derived = derive_structured_relevant(pois, qid)
            report[qid] = {
                "official_count": len(official[qid]),
                "derived_count": len(derived),
                "exact_match": derived == official[qid],
                "missing": len(official[qid] - derived),
                "extra": len(derived - official[qid]),
                "kind": "attribute-recomputed",
            }
        elif qid == "Q001":
            report[qid] = {
                "official_count": len(official[qid]),
                "derived_count": len(pois),
                "exact_match": official[qid] == {p["poi_id"] for p in pois},
                "kind": "whole region",
            }
        elif qid == "Q002":
            derived = {p["poi_id"] for p in pois if p["relevance"] == 1}
            report[qid] = {
                "official_count": len(official[qid]),
                "derived_count": len(derived),
                "exact_match": official[qid] == derived,
                "kind": "all relevance-1 POIs",
            }
        else:
            report[qid] = {
                "official_count": len(official[qid]),
                "derived_count": None,
                "exact_match": None,
                "kind": "official hand labels only",
            }
    return report


def derive_full_qrels(full_pois: Sequence[dict], official_650: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    """
    Build labels for the optional 1,088-POI run.

    Q001/Q002/Q003/Q004/Q009-Q012 are recomputed with the same rules that
    reproduce the official 650 labels exactly.  Q006-Q008 use the official
    Museo del Prado id.  Q005 uses the official 7 curated sports ids (a lower
    bound because the extra 438 POIs were never manually labelled for sports).
    """
    full_ids = {p["poi_id"] for p in full_pois}
    qrels: Dict[str, Set[str]] = {}
    for qid in QIDS:
        if qid in OFFICIAL_ONLY_QIDS:
            qrels[qid] = set(official_650[qid]) & full_ids
        else:
            qrels[qid] = derive_structured_relevant(full_pois, qid)
    return qrels


# ---------------------------------------------------------------------------
# Writers (processed, human-readable artefacts)
# ---------------------------------------------------------------------------
def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_qrels(path: Path, qrels: Dict[str, Set[str]], prefix: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("query_id\tpoi_id\trelevance\n")
        for qid in QIDS:
            for poi_id in sorted(qrels[qid]):
                query_id = f"{prefix}{qid}"
                handle.write(f"{query_id}\t{poi_id}\t1\n")


def _text_hash(texts: Sequence[str]) -> str:
    digest = hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()
    return digest[:12]


def prepare_all(write: bool = True) -> dict:
    """Normalise everything and write processed files; return a summary dict."""
    questions = load_questions()
    summary = {
        "source": {
            "paper_doi": "10.1145/3831675",
            "zenodo_doi": "10.5281/zenodo.20889037",
            "github": "https://github.com/dncampo/real-time-spatial-rag-for-smart-cities",
        },
        "query_location": query_location(),
        "subsets": {},
        "questions": questions,
        "category_counts": {},
    }
    for q in questions:
        summary["category_counts"][q["category"]] = summary["category_counts"].get(q["category"], 0) + 1

    combined_qrels: Dict[str, Set[str]] = {}
    for subset in config.SUBSET_NAMES:
        pois = load_pois(subset)
        qrels = load_official_qrels(subset)
        validation = validate_official_against_attributes(subset)
        summary["subsets"][subset] = {
            "n_pois": len(pois),
            "n_questions": len(questions),
            "qrels_counts": {qid: len(qrels[qid]) for qid in QIDS},
            "validation": validation,
            "coordinate_bounds": {
                "lon_min": min(p["lon"] for p in pois),
                "lon_max": max(p["lon"] for p in pois),
                "lat_min": min(p["lat"] for p in pois),
                "lat_max": max(p["lat"] for p in pois),
            },
        }
        if write:
            _write_jsonl(config.PROCESSED_DIR / f"pois_{subset}.jsonl", pois)
            _write_qrels(config.PROCESSED_DIR / f"qrels_{subset}.tsv", qrels)
            for qid in QIDS:
                combined_qrels[f"{subset}:{qid}"] = set(qrels[qid])

    # Full collection (optional run) -------------------------------------------------
    full_pois = load_pois(config.FULL_NAME)
    full_qrels = derive_full_qrels(full_pois, load_official_qrels("650"))
    summary["subsets"][config.FULL_NAME] = {
        "n_pois": len(full_pois),
        "n_questions": len(questions),
        "qrels_counts": {qid: len(full_qrels[qid]) for qid in QIDS},
        "labels": "derived (Q005 official lower bound; Q006-Q008 official id)",
        "coordinate_bounds": {
            "lon_min": min(p["lon"] for p in full_pois),
            "lon_max": max(p["lon"] for p in full_pois),
            "lat_min": min(p["lat"] for p in full_pois),
            "lat_max": max(p["lat"] for p in full_pois),
        },
    }
    if write:
        _write_jsonl(config.PROCESSED_DIR / f"pois_{config.FULL_NAME}.jsonl", full_pois)
        _write_qrels(config.PROCESSED_DIR / f"qrels_{config.FULL_NAME}.tsv", full_qrels)
        with open(config.PROCESSED_DIR / "qrels_full_1088_notes.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "Q001": "all 1088 POIs",
                    "Q002": "all POIs with relevance == 1",
                    "Q003": "first price number in [10,20] (rule reproduces official 650 labels)",
                    "Q004": "first price number == 0 (rule reproduces official 650 labels)",
                    "Q005": "official 7 curated sports ids from 650; lower bound for 1088",
                    "Q006-Q008": "official Museo del Prado id urn:ngsi-ld:PoI:5",
                    "Q009-Q012": "attribute rules reproduced exactly on official 650 labels",
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

    if write:
        _write_jsonl(config.PROCESSED_DIR / "queries.jsonl", questions)
        with open(config.PROCESSED_DIR / "qrels_all.tsv", "w", encoding="utf-8") as handle:
            handle.write("query_id\tpoi_id\trelevance\n")
            for query_id in sorted(combined_qrels):
                for poi_id in sorted(combined_qrels[query_id]):
                    handle.write(f"{query_id}\t{poi_id}\t1\n")
        with open(config.PROCESSED_DIR / "query_locations.json", "w", encoding="utf-8") as handle:
            json.dump(query_location(), handle, ensure_ascii=False, indent=2)
        with open(config.PROCESSED_DIR / "dataset_summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

    summary["full_poi_text_hash"] = _text_hash([poi_text(p) for p in full_pois])
    return summary
