# Hybrid Spatial-Lexical-Semantic Information Retrieval for Urban Environments

**IT550 Information Retrieval — Research Project Report**  
**Dhirubhai Ambani University**

---

## Abstract

Urban Point-of-Interest (POI) search requires combining geographic constraints with natural-language relevance. Campo et al. (2026) introduced a Spatial Retrieval-Augmented Generation (RAG) pipeline that filters Madrid POIs by location and retrieves candidates using dense embeddings (`all-MiniLM-L6-v2`) with optional cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), reporting only Precision and Recall. We replicate their spatial-dense baseline (`E4`) and reranker (`E4_rerank`) and extend the pipeline with Spanish-aware BM25 (`E5`), an `EN->ES` dictionary query-translation BM25 variant (`E5_es_trans`, `E6_es_trans`), and Reciprocal Rank Fusion (`E6`, `k=60`). Using **independent, non-circular graded labels** (`independent_lexicon_v2`, `circular_dense_used=false`; 100-pair manual spot-check agreement `92%`, Cohen's $\kappa = 0.8560$ graded / $0.8769$ binary), `110` bilingual (`en`/`es`) queries across 5 query types, and 4 collection scales (`10`, `100`, `650`, `1,088`), we evaluate `Precision@10`, `Recall@10`, `NDCG@10`, `MRR`, `MAP`, `R-Precision`, and latency. On `n=650`, spatial filtering first lifts `E4` over non-spatial `E3` by `+0.1851` `NDCG@10` (`p = 0.0036`) on `1–3 km` landmark queries. Overall, `E4` (`0.6792` `NDCG@10`, `27.63 ms`) outperforms `E6` (`0.5296`, `32.98 ms`; test-split difference `-0.1419`, `p = 1.46e-5`) due to English-to-Spanish vocabulary mismatch in BM25. `EN->ES` query translation significantly improves BM25 (`+0.0483` `NDCG@10` on test, `p = 0.0139`) and beats `E4` on `paraphrase_intent` (`0.6936` vs `0.5645`). Finally, the cross-encoder reranker (`E4_rerank`, `E6_rerank`) does not improve `NDCG@10` over `E4` (`-0.0421` on test, `p = 0.0724`) while costing ~16x more latency (`449.66 ms` vs `27.63 ms`).

---

## 1. Introduction & Contributions

Campo et al. (2026) evaluated a spatial-then-dense RAG architecture on Madrid POIs using only Precision and Recall over 12 English queries. We contribute:
1. **Faithful replication** of their spatial-dense baseline (`E4`) and cross-encoder reranker (`E4_rerank`).
2. **Hybrid Spatial-Lexical-Semantic retrieval (`E6`)** and **`EN->ES` query translation (`E5_es_trans`, `E6_es_trans`)** strictly *after* haversine spatial filtering.
3. **Non-circular bilingual evaluation**: `110` queries (`55` base $\times$ `en`/`es`), `1–3 km` vs `10 km` spatial regime comparison, `NDCG@10`/`MRR`/`MAP`/`R-Precision`/latency, paired significance tests with 95% bootstrap CIs, and a CLI RAG demo with faithfulness verification (`scripts/demo.py`).

---

## 2. Related Work

- **Spatial RAG:** Campo, Conde, Alonso, Huecas, Salvachúa, and Reviriego (*"Real-time Spatial Retrieval Augmented Generation for Urban Environments"*, ACM TIST 2026, DOI `10.1145/3831675`, arXiv `2505.02271`).
- **Lexical Retrieval (BM25):** Robertson and Zaragoza (*FnTIR*, 2009), `BM25Okapi`.
- **Dense Semantic Retrieval:** Reimers and Gurevych (*Sentence-BERT*, EMNLP 2019).
- **Reciprocal Rank Fusion (RRF):** Cormack, Clarke, and Buettcher (*SIGIR*, 2009), $\text{RRF}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$ with $k = 60$.

---

## 3. Method & Data

1. **Spatial Filter First (`src/spatial.py`):** Haversine distance ($R = 6371.0088\text{ km}$) between query `(lat, lon)` and POI `[lon, lat]`. Out-of-radius POIs never enter ranking.
2. **BM25 (`src/bm25_retriever.py`):** `BM25Okapi` (`k1=1.5`, `b=0.75`) over `title + description` with NFKD accent stripping, lowercasing, and bilingual stopwords, plus deterministic `EN->ES` dictionary translation (`translate_en_to_es`).
3. **Dense & Reranker (`src/dense_retriever.py`, `src/reranker.py`):** Cosine similarity over `sentence-transformers/all-MiniLM-L6-v2` (384-d) and optional `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-25 to top-10).
4. **RRF (`src/fusion.py`):** $\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1}{60 + \text{rank}_{\text{Dense}}(d)}$.
5. **RAG (`src/rag.py`, `scripts/demo.py`):** Top-$N$ fused POIs passed to Ollama (`llama3.2`) or extractive fallback, verified with `check_faithfulness`.

**Data & Independent Labels:** Zenodo `10.5281/zenodo.20889037` (`poi_10`, `poi_100`, `poi_650`) + GitHub `poi_1088` (synthetic GPT-4o Spanish POIs). `110` queries (`78` test / `32` dev): `paper12` (official GT), `attribute_filter` (exact field predicates), `named_entity` (exact ID/title), and `category_keyword`/`paraphrase_intent`/`spatial_phrase` (`1–3 km` at Prado, Retiro, Sol, Bernabéu, Plaza Mayor) judged over top-10 pools by `independent_lexicon_v2` (`circular_dense_used=false`, `llm_assisted=false`, graded `0/1/2` capped at `15`). Manual 100-pair spot-check ([spotcheck_100.csv](file:///e:/sem-7/ir/new%20project/data/processed/spotcheck_100.csv)): **92.0% graded agreement (Cohen's $\kappa = 0.8560$)** and **94.0% binary agreement (Cohen's $\kappa = 0.8769$)**.

---

## 4. Results

### 4.1 Main Comparison (`n = 650`, 110 Queries)

| System | P@10 | R@10 | NDCG@10 | MRR | MAP | Mean Lat (ms) | p95 Lat (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` Spatial only | 0.1648 | 0.2328 | 0.3497 | 0.4097 | 0.2192 | 11.46 | 16.58 |
| `E2` BM25 only | 0.2370 | 0.3525 | 0.4310 | 0.4666 | 0.2566 | 0.73 | 1.15 |
| `E3` Dense only (`all-MiniLM-L6-v2`) | 0.3981 | 0.5086 | 0.6483 | 0.7341 | 0.4343 | 16.01 | 20.66 |
| `E4` Spatial + Dense (paper baseline) | **0.4194** | **0.5301** | **0.6792** | **0.7565** | **0.4660** | 27.63 | 34.48 |
| `E5` Spatial + BM25 | 0.2463 | 0.3599 | 0.4443 | 0.4780 | 0.2706 | 7.65 | 14.37 |
| `E6` Spatial + BM25 + Dense + RRF (`k=60`) | 0.2861 | 0.3996 | 0.5296 | 0.6310 | 0.3287 | 32.98 | 39.87 |
| `E5_es_trans` (BM25 + EN→ES trans) | 0.2843 | 0.4001 | 0.4992 | 0.5695 | 0.3085 | 8.52 | 16.41 |
| `E6_es_trans` (RRF + EN→ES trans) | 0.3056 | 0.4231 | 0.5572 | 0.6699 | 0.3494 | 33.86 | 41.80 |
| `E4_rerank` (`ms-marco-MiniLM-L-6-v2`) | 0.3556 | 0.4762 | 0.6247 | 0.7287 | 0.4103 | 449.66 | 561.71 |
| `E6_rerank` (`ms-marco-MiniLM-L-6-v2`) | 0.3046 | 0.4240 | 0.5679 | 0.6738 | 0.3687 | 465.19 | 573.84 |

![Systems comparison on n=650](../figures/systems_comparison_650.png)

### 4.2 Significance Tests (`test` split, `NDCG@10`, `n = 650`)

| Comparison | Slice | `n` | Mean Diff | 95% Bootstrap CI | Paired-t `p` | Bootstrap `p` |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `E6 vs E4` | `test` | 76 | -0.1419 | [-0.2025, -0.0839] | `1.46e-5` | `0.0000` |
| `E5_es_trans vs E5` | `test` | 76 | **+0.0483** | [+0.0153, +0.0902] | `0.0139` | `0.0012` |
| `E4 vs E3` | `1–3 km` (all / test) | 18 / 12 | **+0.1851** / +0.1401 | [+0.0860, +0.2896] | `0.0036` / `0.0595` | `0.0004` / `0.0132` |
| `E4_rerank vs E4` | `test` | 76 | -0.0421 | [-0.0878, +0.0020] | `0.0724` | `0.0628` |

### 4.3 Per-Language & Per-Category Breakdown (`test` split, `n = 650`)

- **By Language (`NDCG@10`):** English (`n=38`): `E4=0.6062`, `E5=0.3504`, `E5_es_trans=0.4470`, `E6=0.4488`, `E6_es_trans=0.4819`. Spanish (`n=38`): `E4=0.6225`, `E5=0.4437`, `E6=0.4961`.
- **By Category (`NDCG@10`):** `E4` leads on `named_entity` (`0.9590`), `spatial_phrase` (`0.8316`), and `category_keyword` (`0.4023`). **`E5_es_trans` beats `E4` on `paraphrase_intent`** (`0.6936` vs `0.5645`) and edges `E4` on `attribute_filter` (`0.3439` vs `0.3348`).
- **Subset `10` (`NDCG@10` / `MRR` / `MAP`):** `P@10` and `R@10` are identical across systems by construction when all 10 POIs are returned; rank-sensitive metrics are `E4` (`0.8575`/`0.8260`/`0.7838`), `E6` (`0.8670`/`0.7983`/`0.8070` on test), `E4_rerank` (`0.8993`/`0.8612`/`0.8558` all).

![Per-category NDCG@10](../figures/per_category_ndcg_650.png)
![Quality vs latency](../figures/quality_vs_latency.png)

---

## 5. Reranker, Error Analysis, Limitations & Conclusion

- **Cross-Encoder Reranker (`E4_rerank`, `E6_rerank`):** Does **not** improve `NDCG@10` over `E4` (`0.6247` vs `0.6792` all; `-0.0421` on test, `p = 0.0724`) and costs **~16x more latency** (`449.66 ms` / `465.19 ms` vs `27.63 ms` / `32.98 ms` on CPU), because `ms-marco-MiniLM-L-6-v2` is trained on English passages while POIs are Spanish.
- **Error Analysis (`X_PA01_en`: *"Where can I see famous art in Madrid?"*):** `E4 = 0.936`, `E5 = 0.000`, `E6 = 0.438`. BM25 matched only the generic city word `"Madrid"` (*Sede de la Comunidad de Madrid*, *Héroes de Madrid*), pulling down `E6`.
- **Limitations:** (1) Synthetic GPT-4o Spanish POIs; (2) rule-based lexicon labels (`independent_lexicon_v2`, though validated with $\kappa = 0.8560$); (3) small `1–3 km` spatial query set (`10` base / `20` bilingual queries); (4) English-to-Spanish language mismatch for BM25 and the English reranker.
- **Conclusion:** Spatial filtering first helps strongly under tight radii (`+0.1851` `NDCG@10`); dense retrieval (`E4`) outperforms BM25 (`E5`) on this corpus; `BM25 + RRF` (`E6`) does not beat `E4` overall (`-0.1419` on test); and the cross-encoder reranker adds ~16x latency with no gain.
