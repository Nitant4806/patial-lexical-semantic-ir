"""
Central configuration for the Hybrid Spatial-Lexical-Semantic IR project.

All paths, dataset definitions, default parameters and the official query
categories live here so that every script behaves consistently and the whole
experiment is reproducible.

Reference paper:
    David Nazareno Campo et al. "Real-time Spatial Retrieval Augmented
    Generation for Urban Environments", ACM TIST (2026),
    DOI 10.1145/3831675.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional .env loading (never required for the retrieval experiments)
# ---------------------------------------------------------------------------
try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
except Exception:  # pragma: no cover - dotenv is optional
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

PAPER_DIR = RAW_DIR / "paper"
GT_DIR = PAPER_DIR / "ground_truth"
QUESTIONS_FILE = PAPER_DIR / "questions_pois.json"
FULL_POI_FILE = RAW_DIR / "full" / "poi_1088.json"
REFERENCE_DIR = RAW_DIR / "reference"

EMBEDDING_CACHE_DIR = PROCESSED_DIR / "embeddings"

for _d in (PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, REPORT_DIR, EMBEDDING_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Paper data definitions
# ---------------------------------------------------------------------------
# The three tourism collections released with the paper (Zenodo record 20889037).
SUBSET_FILES = {
    "10": PAPER_DIR / "poi_10.json",
    "100": PAPER_DIR / "poi_100.json",
    "650": PAPER_DIR / "poi_650.json",
}
SUBSET_NAMES = ["10", "100", "650"]
FULL_NAME = "1088"

# The paper uses one fixed Madrid bounding box for all 12 tourism questions.
# Polygon coordinates taken verbatim from the released result workbooks:
#   lon_min, lat_min, lon_max, lat_max
PAPER_BBOX = (
    -3.776206970214844,
    40.3655118698086,
    -3.63149642944336,
    40.46797608552582,
)

# Centre of the paper's bounding box.  Used as the user location for every
# query because the released data has no per-query location.
QUERY_LON = (PAPER_BBOX[0] + PAPER_BBOX[2]) / 2.0
QUERY_LAT = (PAPER_BBOX[1] + PAPER_BBOX[3]) / 2.0

# Project default radius (spec) and the radius used for paper-faithful runs.
DEFAULT_RADIUS_KM = 3.0
PAPER_REGION_RADIUS_KM = 10.0  # encloses the bbox (max corner distance ~8.35 km)
MAIN_RADIUS_KM = float(os.getenv("MAIN_RADIUS_KM", PAPER_REGION_RADIUS_KM))

RADIUS_GRID = [1.0, 3.0, 5.0, 10.0]

# ---------------------------------------------------------------------------
# Retrieval / evaluation parameters
# ---------------------------------------------------------------------------
EVAL_CUTOFF = 10
RRF_K = int(os.getenv("RRF_K", "60"))
RRF_K_GRID = [10, 30, 60, 100]
RRF_WEIGHT_GRID = [(0.3, 0.7), (0.5, 0.5), (0.7, 0.3)]

BM25_K1 = 1.5
BM25_B = 0.75

DENSE_MODEL_NAME = os.getenv("DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MULTILINGUAL_MODEL_NAME = os.getenv(
    "MULTILINGUAL_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
EMBEDDING_DIM = 384
# "auto" -> sentence-transformers.  A fallback is NEVER used silently: callers
# must pass allow_fallback=True (and report it) or the backend factory raises.
DENSE_BACKEND = os.getenv("DENSE_BACKEND", "auto")
ALLOW_FALLBACK = os.getenv("ALLOW_FALLBACK", "0") == "1"

# Paper-faithful retrieval pipeline: dense top-k then optional cross-encoder.
PAPER_TOPK = int(os.getenv("PAPER_TOPK", "25"))
PAPER_RERANK_N = int(os.getenv("PAPER_RERANK_N", "10"))
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Query-label adjudication.  "auto" tries Ollama, then a local HF model, then
# the documented deterministic surrogate (recorded in every artefact).
ADJUDICATOR = os.getenv("ADJUDICATOR", "auto")
ADJUDICATOR_HF_MODEL = os.getenv("ADJUDICATOR_HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADJUDICATOR_OLLAMA_MODEL = os.getenv("ADJUDICATOR_OLLAMA_MODEL", "qwen2.5:0.5b")

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# ---------------------------------------------------------------------------
# The 12 official tourism questions and our category mapping.
# The released set contains no explicit "within X km / near me" phrasing, so
# the spatial_phrase category is reported as N/A (see README limitations).
# ---------------------------------------------------------------------------
QUERY_CATEGORIES = {
    "Q001": "paraphrase_intent",
    "Q002": "category_keyword",
    "Q003": "category_keyword",
    "Q004": "category_keyword",
    "Q005": "category_keyword",
    "Q006": "named_entity",
    "Q007": "named_entity",
    "Q008": "named_entity",
    "Q009": "category_keyword",
    "Q010": "category_keyword",
    "Q011": "category_keyword",
    "Q012": "category_keyword",
}

CATEGORY_LABELS = {
    "named_entity": "Named-entity / exact-name",
    "category_keyword": "Category / keyword / attribute",
    "paraphrase_intent": "Paraphrase / open intent",
    "attribute_filter": "Attribute filter (exact field labels)",
    "spatial_phrase": "Spatial phrase (near <anchor>)",
}

# ---------------------------------------------------------------------------
# Systems to compare
# ---------------------------------------------------------------------------
SYSTEMS = {
    "E1": {
        "name": "E1 Spatial only (distance)",
        "short": "Spatial only",
        "spatial": True,
        "lexical": False,
        "dense": False,
    },
    "E2": {
        "name": "E2 BM25 only (no spatial filter)",
        "short": "BM25 only",
        "spatial": False,
        "lexical": True,
        "dense": False,
    },
    "E3": {
        "name": "E3 Dense only (no spatial filter)",
        "short": "Dense only",
        "spatial": False,
        "lexical": False,
        "dense": True,
    },
    "E4": {
        "name": "E4 Spatial + Dense (paper baseline)",
        "short": "Spatial+Dense",
        "spatial": True,
        "lexical": False,
        "dense": True,
    },
    "E5": {
        "name": "E5 Spatial + BM25",
        "short": "Spatial+BM25",
        "spatial": True,
        "lexical": True,
        "dense": False,
    },
    "E6": {
        "name": "E6 Spatial + BM25 + Dense + RRF (proposed)",
        "short": "Hybrid RRF",
        "spatial": True,
        "lexical": True,
        "dense": True,
    },
    # Same-corpus controls: no spatial filter, but retrieval restricted to the
    # region corpus so that fusion gains can be isolated from corpus size.
    "E2r": {
        "name": "E2r BM25 only, region corpus (control)",
        "short": "BM25 region",
        "spatial": False,
        "lexical": True,
        "dense": False,
        "region_corpus": True,
    },
    "E3r": {
        "name": "E3r Dense only, region corpus (control)",
        "short": "Dense region",
        "spatial": False,
        "lexical": False,
        "dense": True,
        "region_corpus": True,
    },
}

MAIN_SYSTEMS = ["E1", "E2", "E3", "E4", "E5", "E6"]
CONTROL_SYSTEMS = ["E2r", "E3r", "E4", "E5", "E6"]
ALL_SYSTEMS = ["E1", "E2", "E3", "E4", "E5", "E6", "E2r", "E3r"]

METRIC_NAMES = ["precision@10", "recall@10", "ndcg@10", "mrr", "map", "r_precision"]


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for Python, NumPy and (if available) PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def safe_name(name: str) -> str:
    """Make a model/corpus name safe for a file path."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
