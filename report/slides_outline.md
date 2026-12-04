# Presentation Slides Outline (12 Slides)

## Slide 1: Title
- **Title:** Hybrid Spatial-Lexical-Semantic Information Retrieval for Urban Environments
- **Course:** IT550 Information Retrieval — Dhirubhai Ambani University
- **Reference Paper:** Campo et al., *ACM TIST* (2026), DOI `10.1145/3831675`

## Slide 2: Problem Statement
- Urban POI search must satisfy **both** geographic constraints (`(lat, lon, radius)`) and natural-language intent.
- Pure dense retrieval can miss Spanish domain terms; pure BM25 misses cross-lingual queries; text retrieval cannot solve numeric/boolean attribute filters.

## Slide 3: Reference Paper (Campo et al., 2026)
- Pipeline: Madrid NGSI-LD POIs $\rightarrow$ spatial filter $\rightarrow$ dense retrieval (`all-MiniLM-L6-v2`, 384-d, top-25) $\rightarrow$ optional cross-encoder (`ms-marco-MiniLM-L-6-v2`, top-10) $\rightarrow$ LLM answer.
- Gap: Reports only Precision and Recall on 12 English queries; no lexical baseline, no RRF, no `NDCG@10`/`MRR`/`MAP`, no tight-radius spatial test.

## Slide 4: Our Contribution
- Replicate `E4` (Spatial + Dense) and `E4_rerank` faithfully.
- Add **Spanish-aware BM25** (`E5`), **`EN->ES` dictionary query translation** (`E5_es_trans`, `E6_es_trans`), and **RRF** (`E6`, `k=60`).
- Build a **110-query bilingual (EN/ES) benchmark** with **independent, non-circular graded labels** ($\kappa = 0.8560$ graded / $0.8769$ binary) and `1–3 km` landmark spatial queries.

## Slide 5: Pipeline Architecture
```text
(Query, lat, lon, radius)
   │
   ▼
[1. Haversine Spatial Filter]  ──► Guarantees 0 out-of-radius POIs
   │
   ├──► [2a. Spanish BM25 (+ EN->ES)] ──┐
   │                                    ├──► [3. RRF (k=60)] ──► Top-N ──► [4. Grounded RAG]
   └──► [2b. Dense Cosine] ─────────────┘
```

## Slide 6: Dataset & Independent Labeling
- Zenodo `10.5281/zenodo.20889037` (`poi_10`, `poi_100`, `poi_650`) + GitHub `poi_1088` (synthetic GPT-4o Spanish POIs).
- `110` bilingual queries (`78` test / `32` dev): `paper12`, `named_entity`, `category_keyword`, `paraphrase_intent`, `attribute_filter`, `spatial_phrase` (`1–3 km` at Prado, Retiro, Sol, Bernabéu, Plaza Mayor).
- `independent_lexicon_v2` (`circular_dense_used=false`), 100-pair spot-check: **92% agreement, $\kappa = 0.8560$**.

## Slide 7: Experimental Setup
- Systems `E1`–`E6`, `E5_es_trans`, `E6_es_trans`, `E4_rerank`, `E6_rerank`.
- Metrics at cutoff 10: `P@10`, `R@10`, `NDCG@10`, `MRR`, `MAP`, `R-Precision` (`paper12`), plus `mean` and `p95` latency.

## Slide 8: Main Results (`n = 650`)
- `E4` (Spatial + Dense): `P@10 = 0.4194`, `R@10 = 0.5301`, `NDCG@10 = 0.6792`, `MRR = 0.7565`, `MAP = 0.4660` (`27.6 ms`).
- `E5` (Spatial + BM25): `NDCG@10 = 0.4443` (`7.7 ms`) | `E5_es_trans`: `0.4992` (`8.5 ms`).
- `E6` (RRF `k=60`): `0.5296` (`33.0 ms`) | `E6_es_trans`: `0.5572` (`33.9 ms`) — `E6` trails `E4` on test (`-0.1419`, `p = 1.46e-5`).

## Slide 9: Spatial Filter Impact & Per-Type/Language Analysis
- **Tight-radius (`1–3 km`):** Spatial filter lifts `E4` over `E3` by **`+0.1851` `NDCG@10`** (`p = 0.0036`).
- **EN->ES translation:** Significantly improves BM25 (`+0.0483` on test, `p = 0.0139`); `E5_es_trans` beats `E4` on `paraphrase_intent` (`0.6936` vs `0.5645`).
- **Error case:** `X_PA01_en` (*"Where can I see famous art in Madrid?"*): BM25 matched `"Madrid"` (`E4=0.936, E5=0.000, E6=0.438`).

## Slide 10: Reranker & Latency Tradeoff (RQ4)
- `E2` BM25: `0.73 ms` | `E5`: `7.65 ms` | `E4`: `27.63 ms` | `E6`: `32.98 ms`.
- **Reranker (`E4_rerank`, `E6_rerank`):** Costs **~16x more latency** (`449.66 ms` / `465.19 ms` on CPU) with **no `NDCG@10` gain** (`0.6247` vs `0.6792`; `-0.0421` on test, `p = 0.0724`).

## Slide 11: CLI RAG Demo (`scripts/demo.py`)
- Query: *"Where can I see famous art in Madrid?"* (`radius = 3.0 km`, `590` eligible POIs).
- Side-by-side BM25 / Dense / RRF top-5 lists and grounded RAG answer (`faithful=True, hallucinated=0`).

## Slide 12: Limitations & Conclusion
- **Limitations:** Synthetic GPT-4o POIs, rule-based lexicon labels ($\kappa = 0.8560$), small `1–3 km` spatial query set, EN-to-ES language mismatch.
- **Conclusion:** Spatial filtering helps strongly under tight radii; dense (`E4`) > BM25 (`E5`) on this corpus; BM25+RRF (`E6`) does not beat `E4`; reranker adds ~16x latency with no gain.
