"""
Step 1: inspect the paper's released data and build clean processed files.

Run:
    python scripts/inspect_data.py

Prints schema, sizes, example rows, how ground truth is represented, whether it
is graded or binary, and the assumptions used by the converter.  Also writes
data/processed/{pois_*.jsonl, queries.jsonl, qrels_*.tsv, ...}.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data_loader  # noqa: E402


def section(title: str) -> str:
    return f"\n{'=' * 78}\n{title}\n{'=' * 78}"


def main() -> None:
    lines = []

    def out(text: str = "") -> None:
        print(text)
        lines.append(text)

    out(section("1. DATA PROVENANCE"))
    out("Paper: Campo et al., 'Real-time Spatial Retrieval Augmented Generation")
    out("        for Urban Environments', ACM TIST (2026), DOI 10.1145/3831675")
    out("Official artifacts (linked from the paper):")
    out("  - Zenodo record 20889037 (reference 12): primary retrieval data + questions + ground truth")
    out("  - GitHub dncampo/real-time-spatial-rag-for-smart-cities (footnote 15)")
    out("  - Full 1,088-POI file: data/raw/full/poi_1088.json (verified superset of the Zenodo subsets)")
    out("Checksums: data/raw/PROVENANCE.sha256")

    out(section("2. POI SUBSETS"))
    for subset in config.SUBSET_NAMES:
        pois = data_loader.load_pois(subset)
        rel = Counter(p["relevance"] for p in pois)
        lons = [p["lon"] for p in pois]
        lats = [p["lat"] for p in pois]
        out(f"\npoi_{subset}: {len(pois)} records")
        out(f"  fields: {list(pois[0].keys())}")
        out(f"  relevance distribution: {dict(sorted(rel.items()))}")
        out(f"  lon range: {min(lons):.6f} .. {max(lons):.6f}")
        out(f"  lat range: {min(lats):.6f} .. {max(lats):.6f}")
        out(f"  example: {json.dumps(pois[0], ensure_ascii=False)[:420]}")

    out(section("3. SUBSET RELATIONSHIPS"))
    ids = {s: {p["poi_id"] for p in data_loader.load_pois(s)} for s in config.SUBSET_NAMES}
    out(f"10 subset of 100:  {ids['10'] <= ids['100']}")
    out(f"100 subset of 650: {ids['100'] <= ids['650']}")
    full = data_loader.load_pois(config.FULL_NAME)
    full_ids = {p["poi_id"] for p in full}
    out(f"650 subset of 1088: {ids['650'] <= full_ids}")
    out(f"1088 collection size: {len(full)}")

    out(section("4. QUESTIONS"))
    questions = data_loader.load_questions()
    for q in questions:
        out(f"{q['query_id']}  [{q['category']}]  {q['text']}")
    out(f"\nCategory counts: {dict(Counter(q['category'] for q in questions))}")
    out("NOTE: the released 12 tourism questions contain no explicit 'within X km /")
    out("      near me' phrasing, so the spatial_phrase category is N/A for the main set.")

    out(section("5. GROUND TRUTH REPRESENTATION"))
    gt_path = config.GT_DIR / "poi_650_Q003_ground_truth.json"
    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    out(f"Example file: {gt_path.name}")
    out(json.dumps({k: v for k, v in payload.items() if k != "answer_ids"}, ensure_ascii=False, indent=2))
    out(f"answer_ids (first 3): {payload['answer_ids'][:3]}")
    out("Representation: binary relevant-ID list, NOT graded and NOT TREC qrels.")
    out("Converter output: (query_id, poi_id, relevance=1) in data/processed/qrels_*.tsv")

    out(section("6. OFFICIAL VS ATTRIBUTE-RECOMPUTED LABELS"))
    for subset in config.SUBSET_NAMES:
        report = data_loader.validate_official_against_attributes(subset)
        out(f"\npoi_{subset}:")
        for qid in data_loader.QIDS:
            row = report[qid]
            match = row.get("exact_match")
            match_txt = "n/a" if match is None else str(match)
            out(
                f"  {qid}: official={row['official_count']:>3} "
                f"derived={str(row.get('derived_count')):>4} exact_match={match_txt:<5} "
                f"({row['kind']})"
            )

    out(section("7. FULL 1,088 COLLECTION (OPTIONAL RUN)"))
    official_650 = data_loader.load_official_qrels("650")
    full_qrels = data_loader.derive_full_qrels(full, official_650)
    out(f"Derived qrels counts: { {q: len(v) for q, v in full_qrels.items()} }")
    out("Q005 uses the official 7 curated sports ids (lower bound for 1088).")
    out("Q006-Q008 use the official Museo del Prado id.")

    out(section("8. QUERY LOCATION"))
    out(json.dumps(data_loader.query_location(), ensure_ascii=False, indent=2))

    out(section("9. PROCESSED FILES"))
    summary = data_loader.prepare_all(write=True)
    for path in sorted(config.PROCESSED_DIR.glob("*")):
        if path.is_file():
            out(f"  {path.relative_to(ROOT)}  ({path.stat().st_size} bytes)")

    out(section("10. ASSUMPTIONS (see README)"))
    out("1. The released ground truth is binary; we convert answer_ids to relevance=1.")
    out("2. Q001 ground truth = every POI in the region; Q002 = every relevance-1 POI.")
    out("3. Q003/Q004/Q009-Q012 are recomputed from attributes and match the official")
    out("   labels exactly for the 650 collection (see section 6).")
    out("4. Q005/Q006-Q008 use the official hand labels (no attribute rule is exact).")
    out("5. The data has no per-query user location; we use the paper's fixed bbox centre")
    out("   (-3.703852, 40.416744) and a 10 km main radius (default 3 km; ablation 1/3/5/10).")
    out("6. The 1,088 run uses derived labels; Q005 is a lower bound and is documented.")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.RESULTS_DIR / "data_inspection.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved inspection report to {report_path}")


if __name__ == "__main__":
    main()
