# RAG Retriever Scaling Benchmark

R&D study of how retrieval quality degrades as corpus size grows from **1 K → 10 K → 100 K → 300 K → 1 M passages**, and which retrieval strategies recover it. The project is built as a **deliberate stress test** of a RAG system through scaling — to precisely measure where and why the breaking point appears, and to quantitatively verify which fix actually works.

- **Dataset:** [MS MARCO Passage Ranking](https://huggingface.co/datasets/ms_marco) — 8.84 M real passages with Bing search queries and gold relevance labels
- **Embeddings:** OpenAI `text-embedding-3-small` (1 536-d, L2-normalized)
- **Evaluation:** 107 query–passage pairs; Recall@1, Recall@10, MRR@10, latency p50/p95/p99 — no LLM-as-judge
- **Hardware:** consumer laptop Intel i5-7300HQ, 16 GB RAM, no CUDA

---

## Hypothesis

Working hypothesis (industry prior at the start):

> As corpus scales from 1 K to 1 M passages, **recall@1 degrades faster than recall@10** because the relevant document does not disappear from the top-10 — it only slips from the first position under pressure from semantically similar distractors. **Latency grows linearly** with size (brute-force O(N)) and becomes a bottleneck before recall@10. **Hybrid retrieval (BM25 + dense + RRF)** compensates the recall@1 degradation, because BM25 is stronger on rare terms that dense embeddings dilute in a large corpus.

**Verification results:**

| Hypothesis item | Status | What the data showed |
|---|---|---|
| recall@1 drops faster than recall@10 | ✅ Confirmed | At 1 M BruteForce: recall@1 = 55%, recall@10 = 88% (33 pp gap) |
| Brute-force latency grows linearly | ✅ Confirmed | 0.3 → 2.7 → 25.9 → 79.5 → 271 ms at each ×10 corpus growth |
| Hybrid compensates recall@1 drop | ❌ **Refuted** | Hybrid is worse than BruteForce at all scales (38% vs 55% at 1 M). Note: literature already expected a modest Hybrid effect on MS MARCO (+2–5%); our implementation did not reach even that threshold |

Instead of Hybrid, the main recall fix turned out to be the **CrossEncoder reranker** — at 1 M it yields **+8 pp recall@1 over BruteForce** and **+11 pp over HNSW**. The +11 pp over HNSW falls within the lower bound of the literature range "+10–20% recall@1 from reranker on MS MARCO"; +8 pp over BruteForce is slightly below that range. Reliability note: the eval set is only **107 queries**, so the standard error on recall@1 ≈ ±4–5 pp — differences between retrievers should be treated as indicative, not exact.

---

## Retrievers

| Retriever | Strategy | Role |
|---|---|---|
| **BruteForce** | Exact dot-product numpy, O(N) | Ground-truth quality baseline |
| **HNSW** | Approximate nearest-neighbour FAISS, O(log N) | Latency fix for dense vector search |
| **Hybrid** | BM25 sparse + dense + Reciprocal Rank Fusion | Industry default; recall fix via lexical coverage |
| **Reranker** | HNSW top-100 → CrossEncoder rerank → top-10 | Precision fix; production-grade pattern |

All share the same interface: `build(doc_ids, doc_vecs, doc_texts)` / `search(query_vec, top_k, query_text)`.

---

## Results

The experiment was run in two versions:

- **v1 (baseline)** — three retrievers, Hybrid with the initial "broken" implementation (`n_candidates=100` for any corpus size)
- **v2 (fixed)** — Hybrid with scaled `n_candidates` + CrossEncoder Reranker added

### Degradation curves (v2)

![v2 scaling curves](results/scaling_curves_v2_fixed.png)

Four panels show each retriever's behaviour as a function of corpus size (X-axis in log scale):

- **Recall@1** — the sharpest degradation. BruteForce/HNSW/Reranker cluster together at small corpora (98–100%), diverge after 100 K. Reranker stays the leader at all scales. Hybrid (green line) runs 10–17 pp below throughout.
- **Recall@10** — degradation is much weaker. BruteForce holds 88% even at 1 M. Hybrid drops to 72%.
- **MRR@10** — position-weighted metric. Reranker dominates at all scales (70.8% at 1 M) — it not only places the correct document at rank 1 more often, but also keeps other relevant candidates higher in the ranking.
- **Latency p50 (log scale)** — three distinct regimes: HNSW is nearly flat (0.26→0.7 ms from 1 K to 1 M); BruteForce grows along a straight line with slope ≈1 (linear with N); Hybrid grows with an even steeper slope (BM25 in pure Python is slower than NumPy); Reranker is nearly flat at ~1 500–1 700 ms with minor run-to-run variation.

### Comparison at 1 M passages (v2)

![v2 fix comparison](results/fix_comparison_v2_fixed.png)

Bar chart at the largest corpus — three key observations visible here but not in the raw numbers:

1. **Recall@1: Reranker (63%) > BruteForce (55%) > HNSW (52%) > Hybrid (38%).** Reranker beats even exact search.
2. **Recall@10: BruteForce (88%) > Reranker (86%) > HNSW (84%) > Hybrid (72%).** Reranker loses to BruteForce by 2 pp on recall@10 — this is its quality ceiling: it only sees the top-100 from HNSW, so if the relevant document fell out of that pool the reranker cannot recover it.
3. **MRR@10: Reranker (70.8%) — sole leader with a ≈5.5 pp gap.** This is its real contribution: positionally correct ranking.

Reranker improves **recall@1 by +8 pp over BruteForce** — it pushes the correct document high enough in the ranking that it reaches rank 1 more often. The mechanism behind this gain is not an expanded candidate pool (it is actually narrowed to 100 from HNSW), but more precise ranking within the pool via full cross-attention between query and document. This is why reranker's recall@10 is 2 pp below BruteForce (86% vs 88%): documents HNSW never included in its top-100 are permanently lost to the reranker.

### Hybrid baseline (v1) vs Hybrid with fixed `n_candidates` (v2)

![v1 fix comparison](results/fix_comparison_v1_baseline_broken_hybrid.png)

Comparison of two Hybrid versions at 1 M passages:

| Metric | v1 (n_candidates=100, 0.01% coverage) | v2 (n_candidates=1000, 0.1% coverage) | Change |
|---|---|---|---|
| recall@1 | 40% | 38% | **−2 pp** |
| recall@10 | 75% | 72% | **−3 pp** |
| MRR@10 | 49.4% | 47.4% | **−2 pp** |

The expectation was that increasing `n_candidates` would lift recall (larger pool → higher probability of finding the correct document). In reality recall slightly **dropped**. This is a hard signal: the Hybrid problem here is not the number of candidates but the **quality of the BM25 signal** on this corpus — more bad candidates simply add more noise to the RRF pool.

### Full table (v2)

| Corpus | Retriever | Recall@1 | Recall@10 | MRR@10 | p50 ms | p99 ms | Build s | RAM MB |
|---|---|---|---|---|---|---|---|---|
| 1 K | BruteForce | 98% | 100% | 0.99 | 0.3 | 1.1 | 0.0 | 0.1 |
| 1 K | HNSW | 98% | 100% | 0.99 | 0.3 | 1.0 | 0.1 | 6.3 |
| 1 K | Hybrid | 85% | 96% | 0.89 | 1.9 | 9.3 | 0.0 | 1.8 |
| 1 K | Reranker | **100%** | 100% | **1.00** | 1 492 | 1 999 | 62.3 | 234.8 |
| 10 K | BruteForce | 92% | 99% | 0.95 | 2.7 | 4.7 | 0.0 | 0.0 |
| 10 K | HNSW | 92% | 99% | 0.95 | 0.5 | 1.5 | 3.4 | 60.2 |
| 10 K | Hybrid | 72% | 97% | 0.79 | 19.7 | 53.3 | 0.3 | 10.7 |
| 10 K | Reranker | **98%** | 100% | **0.99** | 1 592 | 2 239 | 20.3 | 274.4 |
| 100 K | BruteForce | 82% | 98% | 0.87 | 25.9 | 29.6 | 0.0 | 0.0 |
| 100 K | HNSW | 81% | 97% | 0.86 | 0.5 | 1.3 | 42.0 | 601.2 |
| 100 K | Hybrid | 53% | 89% | 0.64 | 175.3 | 513.4 | 3.2 | 179.3 |
| 100 K | Reranker | **86%** | 100% | **0.91** | 1 596 | 2 645 | 59.8 | 812.6 |
| 300 K | BruteForce | 66% | 94% | 0.76 | 79.5 | 186.8 | 0.0 | 0.0 |
| 300 K | HNSW | 65% | 92% | 0.75 | 0.6 | 1.3 | 130.9 | 1 798.6 |
| 300 K | Hybrid | 46% | 76% | 0.56 | 593.5 | 1 786.3 | 11.0 | 998.6 |
| 300 K | Reranker | **77%** | 96% | **0.83** | 1 695 | 3 266 | 148.2 | 2 027.2 |
| 1 M | BruteForce | 55% | 88% | 0.65 | 271.1 | 474.5 | 0.0 | 1.2 |
| 1 M | HNSW | 52% | 84% | 0.62 | 0.7 | 6.8 | 521.3 | 3 497.9 |
| 1 M | Hybrid | 38% | 72% | 0.47 | 2 033.2 | **10 460.0** | 39.8 | 4 108.2 |
| 1 M | Reranker | **63%** | 86% | **0.71** | 1 669 | 2 757 | 644.7 | 3 593.5 |

**Breaking point — 300 K.** BruteForce recall@1 drops 32 pp from the 1 K baseline (threshold ≥ 20 pp).

---

## Why these results — a deeper explanation

### 1. recall@1 drops faster than recall@10 — a consequence of dense-space geometry

Each embedding is a point in 1 536-dimensional space. As the corpus grows the density of points around a query increases: among a million documents there are thousands that are semantically close to the query, and the cosine distance between them is small. The relevant passage does not "disappear" — it simply stops being the nearest point, because within radius ε of the query there are now hundreds of near-identical candidates. recall@10 stays at 88% (the passage is still in the top-10 out of a million) — top-1 degrades much more sharply because it requires that exact passage to be first, not just one of a hundred nearby candidates. On the recall@1 graph this appears as a steep slope for BruteForce from 98% to 55%, while recall@10 on the same graph drops only from 100% to 88%.

### 2. Hybrid failed — most likely cause: weak BM25 signal on this query type

BM25 is by design a weighted keyword matcher. It is strong on exact terms, names, error codes, SKUs, legal citations. Weak on synonyms and paraphrases. MS MARCO consists of short search queries like "what is X", "how to Y", "causes of Z", where the lexical overlap between the query and the relevant passage can be small. In this regime the BM25 channel in Hybrid likely contributes more noise than signal — the RRF pool gets polluted with candidates that share words with the query but do not answer it.

This remains a hypothesis: we did not analyse what BM25 specifically returns for our 107 queries, and did not test Hybrid with a better tokeniser. However, there is hard indirect evidence:

v1 → v2 Hybrid comparison: increasing `n_candidates` from 100 to 1000 at 1 M gave **−2 pp recall@1** (40% → 38%). If the only problem were the small pool, a larger pool should have helped. Instead recall dropped — indicating that extra BM25 candidates hurt rather than help. Three measured causes of failure:

- **Fixed `n_candidates=100` in v1** at 1 M — that is 0.01% coverage. Fixed in v2 — recall did not recover.
- **`bm25.get_scores()` — O(N) in pure Python** via `rank_bm25` without inverted-index lookup. This produces 2 033 ms at 1 M — 8× slower than BruteForce NumPy. **Hybrid p99 = 10 460 ms** — catastrophic tail latency.
- **Tokenisation via `str.split()`** — no stop words, no stemming, punctuation left in tokens. How much this degrades BM25 quality was not measured, but it is an obvious candidate for the problem.

**Hybrid is not a fundamentally bad idea** — on a corpus with error codes, SKUs, ICD codes, or legal citations the BM25 signal would likely be stronger. On MS MARCO our implementation did not yield a gain.

### 3. Reranker works — because it solves a different problem than BM25

Low recall@1 combined with high recall@10 is a signal of low precision at the top position: the correct document is in the pool but not at rank 1. This is exactly what a reranker fixes by design.

Architectural difference between bi-encoder (HNSW) and cross-encoder:

- **Bi-encoder** encodes query and document **separately** into two vectors and compares by cosine. All details are compressed into 1 536 numbers; exact word matching, negation, and context are partially lost.
- **Cross-encoder** reads `[CLS] query [SEP] doc [SEP]` as a single transformer input — full self-attention between query and document tokens. Can detect exact word matches, negation, contextual relevance.

This is why reranker **beats even exact search** on recall@1 (63% vs 55%): BruteForce gives the correct ranking by cosine similarity of vectors, but cosine similarity is not a perfect relevance metric for top-1. Cross-encoder ranks directly by learned relevance.

### 4. Reranker ceiling and why it loses to BruteForce on recall@10

In the bar chart at 1 M the reranker has recall@10 = 86% and BruteForce = 88% (−2 pp). This is not measurement error — it is a structural constraint: **the reranker only sees the top-100 from HNSW**. If the relevant document fell outside that pool no reordering can bring it back. BruteForce scans all million and finds candidates HNSW missed. This is the limit of the precision-fix strategy: it catches ranking errors but not candidate-generation errors.

Why reranker was not applied to BruteForce or Hybrid:

- **BruteForce + reranker** makes no performance sense: BruteForce@100 ≈ HNSW@100 in pool quality but is slower in phase 1 (250 ms vs 0.7 ms at 1 M).
- **Hybrid + reranker** is limited by pool quality: the reranker can only reorder what is already in the top-100. If the relevant passage was not included because of poor BM25, the reranker cannot recover it.

### 5. Why reranker latency is constant

On the p50 graph the reranker is nearly flat (1 492 → 1 669 ms from 1 K to 1 M, ~200 ms variation). Reason: the reranker always processes **exactly 100 (query, doc) pairs** regardless of corpus size, because `INITIAL_K=100`. The HNSW phase is negligible (0.7 ms at 1 M); all the cost is in the fixed 100 CrossEncoder passes. This is why index build time grows (62 → 645 s from 1 K to 1 M) while query time stays approximately constant.

### 6. RAM profile: Hybrid is disproportionately expensive

At 1 M:
- HNSW: 3 498 MB
- Reranker: 3 594 MB (+96 MB relative to HNSW — the difference points to CrossEncoder overhead, though direct profiling was not performed)
- **Hybrid: 4 108 MB — the most expensive**

Hybrid consumes more RAM than Reranker despite having no neural network. The likely cause is that `rank_bm25` stores the BM25 index as Python data structures in memory, which carry significant overhead compared to NumPy arrays. In production BM25S or Elasticsearch would handle this more efficiently.

---

## Architecture

```
src/
  retrievers.py         # BruteForce, HNSW, Hybrid, Reranker — single interface
  benchmark.py          # Orchestrator + worker; each corpus size in a subprocess
  plot.py               # 4 panels: R@1, R@10, MRR@10, latency + bar chart
  embed.py              # OpenAI embedding with token-based rate limiter
  build_index.py        # One-time: embed corpus, save embeddings.npy
  verify_embeddings.py  # Order check: cosine ≥ 0.99 on 10 samples

template/
  data_loader.py   # Stream MS MARCO + collect 1 M distractors + 107 eval pairs
  metrics.py       # recall@k, mrr@k, latency percentiles

results/
  scaling_results_v1_baseline_broken_hybrid.csv   # 3 retrievers, broken Hybrid
  scaling_results_v2_fixed.csv                     # 4 retrievers, fixed
  scaling_curves_v{1,2}_*.png  fix_comparison_v{1,2}_*.png
```

---

## Setup and usage

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` → `.env`:

```
OPENAI_API_KEY=sk-...
HF_TOKEN=hf_...   # optional, speeds up MS MARCO streaming
```

```powershell
# Build corpus and embeddings (one-time, ~90 min, ~$2 OpenAI)
python template/data_loader.py    # stream MS MARCO + 1 M distractors
python src/build_index.py         # embed corpus
python src/verify_embeddings.py   # verify order

# Benchmark (~93 min on CPU)
python src/benchmark.py
python src/plot.py results/scaling_results_v2_fixed.csv
```

---

## Production recommendation

A typical end-to-end SLA is **< 2 seconds** from query to LLM response. That budget is split across retrieval + reranking + LLM inference, and the retriever choice is a recall vs latency vs cost trade-off within those constraints.

| Scenario | Recommendation | Why |
|---|---|---|
| Corpus < 50 K, FAQ-style | **HNSW alone** | recall@1 ≈ 81–98%, p50 ≈ 0.5 ms; reranker adds 1.7 s without a worthwhile gain |
| Corpus 100 K–1 M, top-1 matters | **HNSW + CrossEncoder reranker** | +8–11 pp recall@1 at 1 M. On CPU 1.7 s — at the SLA boundary. On GPU latency is much lower (not tested), making real-time serving practical |
| Corpus with error codes, SKUs, legal citations | **Reconsider Hybrid** with a proper tokeniser (BM25S, Elasticsearch) | Our conclusion about Hybrid failure is specific to a paraphrase corpus; on lexically exact queries BM25 adds signal |
| Multi-domain traffic | **Adaptive routing** — classifier routes the query | Simple → no retrieval; single-hop → HNSW; complex → HNSW+rerank |

**What to add on top for a production system:**

1. **Reranker on GPU** — our CPU bottleneck disappears, the recall fix stays.
2. **Query rewriting / HyDE** before retrieval — especially for short or ambiguous queries.
3. **Top-N cache for popular queries** — realistic traffic distributions have a long tail of repeated queries.
4. **Embedding versioning + eval set** — without this it is not safe to migrate between embedding models.

---

## What this project demonstrates

1. **A quantitative breaking point** for dense retrieval on MS MARCO as a function of corpus size (300 K — threshold of ≥ 20 pp drop in recall@1).
2. **Empirical refutation** of the third hypothesis item: Hybrid on paraphrase queries is not a recall fix. The cause is BM25 weakness on synonyms compounded by tokenisation quality. The v1 → v2 Hybrid comparison shows that increasing the candidate pool even worsened recall — the fundamental problem is signal quality, not quantity.
3. **Reranker as the real recall fix** — +8 pp over BruteForce and +11 pp over HNSW at 1 M; MRR@10 70.8% vs 62–65% for baseline retrievers. Reranker ceiling = HNSW pool quality (hence recall@10 at 86% vs 88% for BruteForce).
4. **An engineering template** for reproducible RAG benchmarks on constrained hardware: subprocess isolation, mmap+argsort, token-based rate limiter, checkpoint at every step, two result versions for before/after comparison.