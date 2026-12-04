import pytest

from src.spatial import (
    EARTH_RADIUS_KM,
    bbox_center,
    bbox_covering_radius_km,
    filter_by_radius,
    haversine_km,
    rank_by_distance,
)


def test_haversine_equator_one_degree():
    # One degree of longitude at the equator = 2*pi*R/360 km.
    expected = 2.0 * 3.141592653589793 * EARTH_RADIUS_KM / 360.0
    assert haversine_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(expected, rel=1e-9)


def test_haversine_zero_and_symmetry():
    assert haversine_km(40.4168, -3.7038, 40.4168, -3.7038) == pytest.approx(0.0, abs=1e-12)
    a = haversine_km(40.4168, -3.7038, 40.4138, -3.6921)
    b = haversine_km(40.4138, -3.6921, 40.4168, -3.7038)
    assert a == pytest.approx(b, rel=1e-12)
    assert 0.9 < a < 1.3  # Puerta del Sol -> Prado, roughly 1.1 km


def test_filter_by_radius_never_keeps_out_of_radius():
    pois = [
        {"poi_id": "p1", "lat": 0.0, "lon": 0.009},  # ~1.00 km
        {"poi_id": "p2", "lat": 0.0, "lon": 0.02},   # ~2.22 km
        {"poi_id": "p3", "lat": 0.0, "lon": 0.0},    # 0 km
    ]
    kept = filter_by_radius(pois, 0.0, 0.0, 1.5)
    kept_ids = {p["poi_id"] for p in kept}
    assert kept_ids == {"p1", "p3"}
    assert all(p["distance_km"] <= 1.5 for p in kept)


def test_rank_by_distance():
    pois = [
        {"poi_id": "far", "lat": 0.0, "lon": 0.03},
        {"poi_id": "near", "lat": 0.0, "lon": 0.001},
    ]
    assert rank_by_distance(pois, 0.0, 0.0) == ["near", "far"]


def test_paper_bbox_radius():
    bbox = (-3.776206970214844, 40.3655118698086, -3.63149642944336, 40.46797608552582)
    lat, lon = bbox_center(bbox)
    radius = bbox_covering_radius_km(bbox, lat, lon)
    assert radius < 10.0
    assert radius > 7.0
