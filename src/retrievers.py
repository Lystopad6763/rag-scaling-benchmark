"""
Three retrievers for the RAG scaling benchmark.

BruteForce  -- numpy dot product, O(N) per query, baseline.
HNSW        -- FAISS HNSW approximate index, O(log N), latency fix.
Hybrid      -- BM25 sparse + dense vectors fused with Reciprocal Rank Fusion, recall fix.

All retrievers share the same interface:
    build(doc_ids, doc_vecs, doc_texts=None)
    search(query_vec, top_k=10, query_text=None) -> list[str]

Vectors must be L2-normalised before passing in; dot product then equals cosine similarity.
"""
import numpy as np

RETRIEVER_NAMES = ["brute_force", "hnsw", "hybrid", "reranker"]


class BruteForceRetriever:
    """Exact cosine search via numpy dot product. O(N) per query — the baseline."""

    def build(self, doc_ids, doc_vecs, doc_texts=None):
        self.doc_ids = doc_ids
        self.doc_vecs = doc_vecs

    def search(self, query_vec, top_k=10, query_text=None):
        scores = self.doc_vecs @ query_vec
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [self.doc_ids[i] for i in top_idx]


class HNSWRetriever:
    """FAISS HNSW approximate nearest-neighbour index, O(log N). The latency fix.

    M=16, ef_construction=64 are laptop-safe (about 4x less RAM and build time
    than the server-grade M=32/ef=200, at a ~1-2% recall cost).
    ef_search trades recall vs speed at query time: higher = more accurate, slower.
    """

    def __init__(self, M=16, ef_construction=64, ef_search=64):
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search

    def build(self, doc_ids, doc_vecs, doc_texts=None):
        import faiss
        self.doc_ids = doc_ids
        dim = doc_vecs.shape[1]
        # METRIC_INNER_PRODUCT on L2-normalised vectors == cosine similarity
        self.index = faiss.IndexHNSWFlat(dim, self.M, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = self.ef_construction
        self.index.hnsw.efSearch = self.ef_search
        self.index.add(np.ascontiguousarray(doc_vecs, dtype=np.float32))

    def search(self, query_vec, top_k=10, query_text=None):
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        _, indices = self.index.search(q, top_k)
        return [self.doc_ids[i] for i in indices[0] if i >= 0]


class HybridRetriever:
    """BM25 sparse + dense fused with Reciprocal Rank Fusion. The recall fix.

    Dense embeddings drown rare/specific terms among semantically similar
    distractors as the corpus grows; BM25 is immune (exact term matches score
    high regardless of size). RRF merges both ranked lists without calibrated
    scores: score(doc) = sum(1 / (k + rank)), k=60 standard.

    Fix: n_candidates=None means auto-scale with corpus size.
    Original bug: fixed n_candidates=100 meant only 0.01% of 1M corpus was
    considered, making hybrid worse than brute_force at large scale.
    Formula: max(100, corpus_size // 1000), capped at 1000.
    """

    def __init__(self, rrf_k=60, n_candidates=None):
        self.rrf_k = rrf_k
        self.n_candidates = n_candidates  # None = auto-scale with corpus size

    def build(self, doc_ids, doc_vecs, doc_texts=None):
        from rank_bm25 import BM25Okapi
        if doc_texts is None:
            raise ValueError("HybridRetriever requires doc_texts for BM25 index")
        self.doc_ids = doc_ids
        self.doc_vecs = doc_vecs
        tokenised = [text.lower().split() for text in doc_texts]
        self.bm25 = BM25Okapi(tokenised)

    def search(self, query_vec, top_k=10, query_text=None):
        if query_text is None:
            raise ValueError("HybridRetriever.search() requires query_text")
        n = len(self.doc_ids)
        # auto-scale: at 1M corpus use 1000 candidates (0.1%) not 100 (0.01%)
        auto_k = max(100, min(1000, n // 1000))
        k = min(self.n_candidates if self.n_candidates is not None else auto_k, n)

        dense_scores = self.doc_vecs @ query_vec
        dense_top = np.argpartition(dense_scores, -k)[-k:]
        dense_top = dense_top[np.argsort(dense_scores[dense_top])[::-1]]

        bm25_scores = np.array(self.bm25.get_scores(query_text.lower().split()))
        bm25_top = np.argpartition(bm25_scores, -k)[-k:]
        bm25_top = bm25_top[np.argsort(bm25_scores[bm25_top])[::-1]]

        rrf: dict[int, float] = {}
        for rank, idx in enumerate(dense_top):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_top):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        top_indices = sorted(rrf, key=rrf.__getitem__, reverse=True)[:top_k]
        return [self.doc_ids[i] for i in top_indices]


class RerankerRetriever:
    """HNSW retrieves top-N candidates → cross-encoder re-ranks → top-k.

    This is the course's headline recall fix: cross-encoder reads query+chunk
    together (not as separate vectors), giving a precise relevance score.
    Applied only to top-100 HNSW candidates to keep latency acceptable.

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M params, MS MARCO-trained).
    ~100-200 pairs/sec on CPU — practical for eval (107 queries × 100 candidates).
    For higher quality at the cost of speed: BAAI/bge-reranker-v2-m3 (568M params).
    Expected improvement vs HNSW alone: +10-20% recall@1 (per course lecture).
    """

    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    INITIAL_K = 100  # HNSW candidates before reranking

    def __init__(self, M=16, ef_construction=64, ef_search=64):
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._reranker = None

    def build(self, doc_ids, doc_vecs, doc_texts=None):
        if doc_texts is None:
            raise ValueError("RerankerRetriever requires doc_texts")
        import faiss
        from sentence_transformers import CrossEncoder
        self.doc_ids = list(doc_ids)
        self.doc_texts = list(doc_texts)
        dim = doc_vecs.shape[1]
        self.index = faiss.IndexHNSWFlat(dim, self.M, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = self.ef_construction
        # efSearch must be >= INITIAL_K: if efSearch < k requested, HNSW returns k
        # results but only explored efSearch nodes — last (k - efSearch) candidates
        # are poor quality, degrading the pool the cross-encoder re-ranks.
        self.index.hnsw.efSearch = max(self.ef_search, self.INITIAL_K)
        self.index.add(np.ascontiguousarray(doc_vecs, dtype=np.float32))
        if self._reranker is None:
            self._reranker = CrossEncoder(self.RERANKER_MODEL)

    def search(self, query_vec, top_k=10, query_text=None):
        if query_text is None:
            raise ValueError("RerankerRetriever.search() requires query_text")
        k = min(self.INITIAL_K, len(self.doc_ids))
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        _, indices = self.index.search(q, k)
        valid = [i for i in indices[0] if i >= 0]
        pairs = [(query_text, self.doc_texts[i]) for i in valid]
        scores = self._reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(scores, valid), key=lambda x: x[0], reverse=True)
        return [self.doc_ids[i] for _, i in ranked[:top_k]]


def make_retriever(name):
    return {
        "brute_force": BruteForceRetriever,
        "hnsw"       : HNSWRetriever,
        "hybrid"     : HybridRetriever,
        "reranker"   : RerankerRetriever,
    }[name]()