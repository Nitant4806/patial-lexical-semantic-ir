# Hybrid Spatial-Lexical-Semantic Information Retrieval for Urban Environments

**Course:** IT550 Information Retrieval — Dhirubhai Ambani University  
**Reference Paper:** Campo, Conde, Alonso, Huecas, Salvachúa, Reviriego, *"Real-time Spatial Retrieval Augmented Generation for Urban Environments"*, ACM TIST (2026), DOI: `10.1145/3831675`, arXiv: `2505.02271`.

## Overview & Contribution

The reference paper evaluates a spatial-then-semantic (dense) RAG pipeline over Madrid Points of Interest (POIs) and reports only Precision and Recall. This project:
1. **Replicates** the paper's spatial + dense (`all-MiniLM-L6-v2`, 384-d) baseline (`E4`) and optional cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, top-$n=10$).
2. **Extends** it with **Spanish-aware BM25** lexical retrieval (`rank_bm25.BM25Okapi` with accent stripping and bilingual stopwords), an **`EN->ES` dictionary query-translation BM25 variant** (`E5_es_trans`, `E6_es_trans`), and **Reciprocal Rank Fusion (RRF)** (`score(d) = sum_r 1 / (k + rank_r(d))`, `k=60`).
3. **Evaluates** across four collection sizes (`10`, `100`, `650`, `1,088`), two spatial regimes (`1–3 km` tight-radius landmark queries vs `10 km` whole-region queries), and `110` bilingual (`en`/`es`) queries with **independent, non-circular graded labels** (`independent_lexicon_v2`, Cohen's $\kappa = 0.8560$ graded / $0.8769$ binary), reporting `Precision@10`, `Recall@10`, `NDCG@10`, `MRR`, `MAP`, `R-Precision`, per-query latency, paired significance tests, and RAG faithfulness (`scripts/demo.py`).

---

## Quick Start (3 Commands)

```powershell
pip install -r requirements.txt
python run_all.py --subsets 10,100,650,1088 --skip-multi
python scripts/demo.py --query "Where can I see famous art in Madrid?"
```

*(Pass `--offline` to `run_all.py` once Hugging Face models are cached locally.)*

---

## How Each Module Works (`src/`)

- [`src/config.py`](src/config.py): Centralizes paths, dataset definitions, paper bounding box (`PAPER_BBOX`), default radius (`3.0` km; `10.0` km for whole-region paper bbox coverage), RRF `k=60`, model names, and random seed (`42`).
- [`src/data_loader.py`](src/data_loader.py): Loads NGSI-LD POI JSON files (`poi_10.json`, `poi_100.json`, `poi_650.json`, `poi_1088.json`), normalizes `[lon, lat]` coordinates, loads the paper's 12 questions and binary `ground_truth/*.json`, and derives exact attribute-based qrels where applicable.
- [`src/spatial.py`](src/spatial.py): Vectorized NumPy/Python haversine distance (`EARTH_RADIUS_KM = 6371.0088`), `filter_by_radius` (applied **before** ranking so out-of-radius POIs never enter results), `rank_by_distance` (`E1`), and bounding-box filtering.
- [`src/bm25_retriever.py`](src/bm25_retriever.py): `BM25Okapi` (`k1=1.5`, `b=0.75`) over `title + description` with NFKD accent stripping, lowercasing, alphanumeric tokenization, bilingual stopwords, and deterministic `EN->ES` query translation (`translate_en_to_es`).
- [`src/dense_retriever.py`](src/dense_retriever.py): Encodes POIs and queries with `sentence-transformers/all-MiniLM-L6-v2` (384-d), caches normalized embeddings under `data/processed/embeddings/`, and performs cosine similarity search over eligible POIs.
- [`src/fusion.py`](src/fusion.py): Implements `reciprocal_rank_fusion` (`k=60`) with deterministic tie-breaking by best individual rank then `poi_id`.
- [`src/reranker.py`](src/reranker.py): Optional `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that reranks top-25 candidates to top-10.
- [`src/query_builder.py`](src/query_builder.py) & [`src/adjudicator.py`](src/adjudicator.py): Builds 55 bilingual base queries (110 total in `en`/`es`) using official ground truth, exact attribute predicates, exact named-entity IDs/titles, and top-10 pooling adjudicated by `independent_lexicon_v2` (`circular_dense_used=false`, `llm_assisted=false`, graded `0/1/2` capped at `15` per pooled query).
- [`src/evaluate.py`](src/evaluate.py): Graded `NDCG@10`, `Precision@10`, `Recall@10`, `MRR`, `MAP`, `R-Precision`, paired t-test, and paired bootstrap significance testing.
- [`src/rag.py`](src/rag.py): Grounded RAG prompt builder, Ollama / OpenAI / extractive-fallback providers, and `check_faithfulness`.

---

## Results Summary (`n = 650`, 110 Bilingual Queries)

| System | P@10 | R@10 | NDCG@10 | MRR | MAP | Mean Lat (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` Spatial only | 0.1648 | 0.2328 | 0.3497 | 0.4097 | 0.2192 | 11.46 |
| `E2` BM25 only | 0.2370 | 0.3525 | 0.4310 | 0.4666 | 0.2566 | 0.73 |
| `E3` Dense only (`all-MiniLM-L6-v2`) | 0.3981 | 0.5086 | 0.6483 | 0.7341 | 0.4343 | 16.01 |
| `E4` Spatial + Dense (paper baseline) | **0.4194** | **0.5301** | **0.6792** | **0.7565** | **0.4660** | 27.63 |
| `E5` Spatial + BM25 | 0.2463 | 0.3599 | 0.4443 | 0.4780 | 0.2706 | 7.65 |
| `E6` Spatial + BM25 + Dense + RRF (`k=60`) | 0.2861 | 0.3996 | 0.5296 | 0.6310 | 0.3287 | 32.98 |
| `E5_es_trans` (BM25 + EN→ES translation) | 0.2843 | 0.4001 | 0.4992 | 0.5695 | 0.3085 | 8.52 |
| `E6_es_trans` (RRF + EN→ES translation) | 0.3056 | 0.4231 | 0.5572 | 0.6699 | 0.3494 | 33.86 |
| `E4_rerank` (`ms-marco-MiniLM-L-6-v2`) | 0.3556 | 0.4762 | 0.6247 | 0.7287 | 0.4103 | 449.66 |
| `E6_rerank` (`ms-marco-MiniLM-L-6-v2`) | 0.3046 | 0.4240 | 0.5679 | 0.6738 | 0.3687 | 465.19 |

See [`report/report.md`](report/report.md) for significance tests, `1–3 km` vs `10 km` spatial comparison, per-language/per-category tables, and error analysis.
