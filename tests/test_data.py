import json

import pytest

from src import config, data_loader


def test_official_ground_truth_counts():
    expected = {
        "10": {"Q001": 10, "Q003": 1, "Q004": 8, "Q005": 0, "Q006": 0},
        "100": {"Q001": 100, "Q003": 5, "Q004": 90, "Q005": 2, "Q006": 1},
        "650": {"Q001": 650, "Q003": 7, "Q004": 599, "Q005": 7, "Q006": 1},
    }
    for subset, checks in expected.items():
        qrels = data_loader.load_official_qrels(subset)
        for qid, count in checks.items():
            assert len(qrels[qid]) == count


def test_attribute_labels_match_official_exactly():
    for subset in config.SUBSET_NAMES:
        report = data_loader.validate_official_against_attributes(subset)
        for qid in data_loader.STRUCTURED_QIDS:
            assert report[qid]["exact_match"] is True, (subset, qid, report[qid])


def test_qrels_files_written_and_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    summary = data_loader.prepare_all(write=True)
    assert summary["subsets"]["650"]["n_pois"] == 650
    path = tmp_path / "qrels_650.tsv"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "query_id\tpoi_id\trelevance"
    assert all(line.endswith("\t1") for line in lines[1:])


def test_queries_and_categories():
    questions = data_loader.load_questions()
    assert len(questions) == 12
    assert questions[0]["query_id"] == "Q001"
    assert questions[0]["category"] == "paraphrase_intent"
    assert questions[5]["category"] == "named_entity"


def test_full_qrels_derivation():
    full = data_loader.load_pois(config.FULL_NAME)
    official_650 = data_loader.load_official_qrels("650")
    qrels = data_loader.derive_full_qrels(full, official_650)
    assert len(qrels["Q001"]) == 1088
    assert len(qrels["Q002"]) == sum(1 for p in full if p["relevance"] == 1)
    assert len(qrels["Q005"]) == 7
    assert qrels["Q006"] == {"urn:ngsi-ld:PoI:5"}


def test_query_location_inside_bbox():
    loc = data_loader.query_location()
    assert loc["lat"] == pytest.approx(config.QUERY_LAT)
    assert loc["lon"] == pytest.approx(config.QUERY_LON)
    assert loc["radius_km"] == pytest.approx(config.MAIN_RADIUS_KM)
