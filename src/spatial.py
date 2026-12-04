"""
Spatial filtering.

Default backend: pure Python/NumPy haversine distance (no database).
Optional backend: PostGIS, behind the same ``filter_by_radius`` interface.
The project never imports psycopg2 unless the optional backend is explicitly
requested, so the default pipeline has no database dependency.

The spatial filter is applied FIRST: only POIs whose haversine distance to the
query point is <= radius are passed to BM25 / dense retrieval.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Protocol, Sequence

import numpy as np

from . import config

EARTH_RADIUS_KM = 6371.0088


# ---------------------------------------------------------------------------
# Haversine
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """
    Great-circle distance in kilometres.

    Works with Python scalars or NumPy arrays (broadcasting supported).
    """
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    distance = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    if np.ndim(distance) == 0:
        return float(distance)
    return distance


def annotate_distances(pois: Sequence[dict], lat: float, lon: float) -> List[dict]:
    """Return shallow copies of POIs with a ``distance_km`` field."""
    annotated = []
    for poi in pois:
        item = dict(poi)
        item["distance_km"] = haversine_km(lat, lon, poi["lat"], poi["lon"])
        annotated.append(item)
    return annotated


def filter_by_radius(
    pois: Sequence[dict], lat: float, lon: float, radius_km: float
) -> List[dict]:
    """
    Keep only POIs inside the radius (inclusive) and annotate their distance.

    This is the single spatial entry point used by every experiment.  It is
    called BEFORE retrieval, so no out-of-radius POI can enter a ranking.
    """
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    kept = []
    for poi in annotate_distances(pois, lat, lon):
        if poi["distance_km"] <= radius_km + 1e-12:
            kept.append(poi)
    return kept


def rank_by_distance(pois: Sequence[dict], lat: float, lon: float) -> List[str]:
    """E1: rank eligible POIs by ascending distance, tie-break by id."""
    annotated = annotate_distances(pois, lat, lon)
    annotated.sort(key=lambda p: (p["distance_km"], p["poi_id"]))
    return [p["poi_id"] for p in annotated]


# ---------------------------------------------------------------------------
# Bounding-box helpers (the paper used a fixed bbox)
# ---------------------------------------------------------------------------
def bbox_center(bbox: Sequence[float]) -> tuple:
    lon_min, lat_min, lon_max, lat_max = bbox
    return ((lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0)


def bbox_covering_radius_km(bbox: Sequence[float], lat: float, lon: float) -> float:
    """Smallest radius around (lat, lon) that contains all four bbox corners."""
    lon_min, lat_min, lon_max, lat_max = bbox
    corners = [(lat_min, lon_min), (lat_min, lon_max), (lat_max, lon_min), (lat_max, lon_max)]
    return max(haversine_km(lat, lon, c_lat, c_lon) for c_lat, c_lon in corners)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class SpatialBackend(Protocol):
    """Common interface for spatial filtering backends."""

    name: str

    def filter(self, pois: Sequence[dict], lat: float, lon: float, radius_km: float) -> List[dict]:
        ...


class NumpyHaversineBackend:
    """Default backend: pure NumPy haversine, no database."""

    name = "numpy_haversine"

    def filter(self, pois: Sequence[dict], lat: float, lon: float, radius_km: float) -> List[dict]:
        return filter_by_radius(pois, lat, lon, radius_km)


class PostGISBackend:
    """
    OPTIONAL PostGIS backend (not required by the project).

    Enable only if you have run ``docker-compose up postgis`` and loaded the
    POIs with ``scripts/load_postgis.py``.  Requires ``psycopg2``.

    The query uses ``ST_DWithin`` on a geography column, which is equivalent to
    a haversine radius filter.  The returned ids are intersected with the
    in-memory POI list so the rest of the pipeline is unchanged.
    """

    name = "postgis"

    def __init__(self, dsn: Optional[str] = None, table: str = "pois"):
        self.dsn = dsn or config.os.getenv("POSTGIS_DSN", "")
        self.table = table
        if not self.dsn:
            raise RuntimeError("POSTGIS_DSN is not set; the PostGIS backend is optional.")

    @staticmethod
    def available() -> bool:
        try:
            import psycopg2  # noqa: F401

            return True
        except Exception:
            return False

    def filter(self, pois: Sequence[dict], lat: float, lon: float, radius_km: float) -> List[dict]:
        try:
            import psycopg2
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install psycopg2-binary to use the optional PostGIS backend.") from exc

        with psycopg2.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT poi_id
                    FROM {self.table}
                    WHERE ST_DWithin(
                        geom::geography,
                        ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography,
                        %s
                    )
                    """,
                    (lon, lat, radius_km * 1000.0),
                )
                allowed = {row[0] for row in cur.fetchall()}
        return [dict(p, distance_km=haversine_km(lat, lon, p["lat"], p["lon"]))
                for p in pois if p["poi_id"] in allowed]


def get_backend(name: str = "numpy") -> SpatialBackend:
    """Factory: 'numpy' (default) or 'postgis' (optional)."""
    name = (name or "numpy").lower()
    if name in ("numpy", "haversine", "default"):
        return NumpyHaversineBackend()
    if name == "postgis":
        return PostGISBackend()
    raise ValueError(f"Unknown spatial backend {name!r}")
