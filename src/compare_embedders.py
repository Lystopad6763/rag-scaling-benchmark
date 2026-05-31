"""
Compare BAAI/bge-small-en-v1.5 (local, 384d) vs OpenAI text-embedding-3-small (API, 1536d).

Uses real MS MARCO passages and eval queries from our cache — not synthetic data.

Measures:
  - recall@1 quality on 20 real eval queries
  - throughput on 10000 real passages
  - RAM usage
"""
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import psutil
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from embed import _get_client, _embed_batch

load_dotenv()

CORPUS_CACHE = Path("template/cache/corpus.json")
N_QUALITY    = 20     # eval queries for quality test
N_THROUGHPUT = 2000   # passages for throughput test
SEED         = 42
BGE_PREFIX   = "Represent this sentence for searching relevant passages: "


def l2_norm(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def load_data():
    print("Loading corpus and eval set from cache...")
    data     = json.load(open(CORPUS_CACHE))
    corpus   = data["corpus"]
    eval_set = data["eval_set"]

    rng = random.Random(SEED)

    # pick N_QUALITY eval queries
    queries = eval_set[:N_QUALITY]

    # build a small retrieval pool: all relevant docs + 999 random distractors
    relevant_ids = {rid for q in queries for rid in q["relevant_ids"]}
    relevant_docs = [d for d in corpus if d["id"] in relevant_ids]
    distractors   = [d for d in corpus if d["id"] not in relevant_ids]
    rng.shuffle(distractors)
    pool = relevant_docs + distractors[:999]
    rng.shuffle(pool)

    # 2000 random passages for throughput test
    throughput_docs = rng.sample(corpus, N_THROUGHPUT)

    print(f"  eval queries  : {len(queries)}")
    print(f"  retrieval pool: {len(pool)} docs ({len(relevant_docs)} relevant)")
    print(f"  throughput set: {len(throughput_docs)} docs")
    avg_len = sum(len(d["text"].split()) for d in throughput_docs) / len(throughput_docs)
    print(f"  avg passage len: {avg_len:.0f} words  (real MS MARCO length)")
    return queries, pool, throughput_docs


def recall_at_1(query_vecs, doc_vecs, pool, queries):
    """How often is the #1 result a relevant doc?"""
    hits = 0
    for q, qv in zip(queries, query_vecs):
        relevant = set(q["relevant_ids"])
        scores   = doc_vecs @ qv
        top1_id  = pool[int(np.argmax(scores))]["id"]
        if top1_id in relevant:
            hits += 1
    return hits / len(queries)


# ── BGE local ─────────────────────────────────────────────────────────────────
def run_bge(queries, pool, throughput_docs):
    print("\n" + "=" * 60)
    print("BGE-small-en-v1.5  (local CPU, 384d)")
    print("=" * 60)

    ram_before = psutil.Process().memory_info().rss / 1024 ** 2
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    ram_model = psutil.Process().memory_info().rss / 1024 ** 2
    print(f"Model RAM: +{ram_model - ram_before:.0f} MB")

    pool_texts    = [d["text"] for d in pool]
    query_texts   = [q["query"] for q in queries]
    tput_texts    = [d["text"] for d in throughput_docs]

    doc_vecs = l2_norm(model.encode(pool_texts, batch_size=64,
                                    normalize_embeddings=False,
                                    convert_to_numpy=True).astype(np.float32))
    q_vecs   = l2_norm(model.encode(
        [BGE_PREFIX + t for t in query_texts],
        batch_size=64, normalize_embeddings=False,
        convert_to_numpy=True).astype(np.float32))

    r1 = recall_at_1(q_vecs, doc_vecs, pool, queries)
    print(f"Recall@1 on {N_QUALITY} queries: {r1:.2%}")

    t0 = time.perf_counter()
    model.encode(tput_texts, batch_size=64,
                 normalize_embeddings=True, convert_to_numpy=True,
                 show_progress_bar=True)
    elapsed = time.perf_counter() - t0
    tput = len(tput_texts) / elapsed
    print(f"Throughput : {tput:.0f} passages/sec  ({N_THROUGHPUT} real docs, {elapsed:.1f}s)")
    print(f"Dim: 384  |  Cost: $0  |  No network")
    return r1, tput


# ── OpenAI ────────────────────────────────────────────────────────────────────
def run_openai(queries, pool, throughput_docs):
    print("\n" + "=" * 60)
    print("OpenAI text-embedding-3-small  (API, 1536d)")
    print("=" * 60)

    client     = _get_client()
    pool_texts = [d["text"] for d in pool]
    q_texts    = [q["query"] for q in queries]
    tput_texts = [d["text"] for d in throughput_docs]

    doc_vecs, _ = _embed_batch(client, pool_texts)
    q_vecs,   _ = _embed_batch(client, q_texts)

    r1 = recall_at_1(q_vecs, doc_vecs, pool, queries)
    print(f"Recall@1 on {N_QUALITY} queries: {r1:.2%}")

    # send all N_THROUGHPUT docs in batches of 512
    t0 = time.perf_counter()
    for i in range(0, len(tput_texts), 512):
        _embed_batch(client, tput_texts[i: i + 512])
        print(f"  throughput batch {i//512 + 1}/{-(-len(tput_texts)//512)}", end="\r")
    print()
    elapsed = time.perf_counter() - t0
    tput = len(tput_texts) / elapsed
    print(f"Throughput : {tput:.0f} passages/sec  ({N_THROUGHPUT} real docs, {elapsed:.1f}s)")
    print(f"Dim: 1536  |  Cost: ~$0.02/1M tokens  |  Network required")
    return r1, tput


if __name__ == "__main__":
    queries, pool, tput_docs = load_data()

    bge_r1,   bge_tput   = run_bge(queries, pool, tput_docs)
    oai_r1,   oai_tput   = run_openai(queries, pool, tput_docs)

    print("\n" + "=" * 60)
    print("Comparison summary (real MS MARCO data)")
    print("=" * 60)
    print(f"{'Model':<30} {'Recall@1':>10} {'Throughput':>15} {'Dim':>6} {'Cost/1M':>10}")
    print("-" * 75)
    print(f"{'bge-small-en-v1.5 (local)':<30} {bge_r1:>10.2%} {bge_tput:>14.0f}/s {'384':>6} {'$0':>10}")
    print(f"{'openai text-embedding-3-small':<30} {oai_r1:>10.2%} {oai_tput:>14.0f}/s {'1536':>6} {'$0.02':>10}")
    winner_q = "bge" if bge_r1 > oai_r1 else ("draw" if bge_r1 == oai_r1 else "openai")
    winner_t = "bge" if bge_tput > oai_tput else "openai"
    print(f"\nQuality (recall@1): {winner_q} wins")
    print(f"Throughput        : {winner_t} wins")