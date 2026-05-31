"""
RAG Scaling Benchmark — experiment engine (orchestrator + worker).

One command runs the whole homework end to end:

    .venv\\Scripts\\python src/benchmark.py

It measures how retrieval quality and latency degrade as the corpus grows
1K -> 10K -> 100K -> 300K -> 1M passages, for the three retrievers in
retrievers.py, then calls plot.py to draw the degradation curves.

Why it does NOT freeze the laptop:
  * each corpus size runs in a SEPARATE subprocess (this file relaunches
    itself with --worker --size N), so when a size finishes the process dies
    and the OS reclaims 100% of its RAM — nothing accumulates across sizes;
  * FAISS is capped to 2 threads and the process runs at below-normal priority,
    so the UI stays responsive during the heavy HNSW build;
  * HNSW uses laptop-safe params (see retrievers.py).

This file is the run engine only. Concerns live in separate files:
  retrievers.py -- the three retriever implementations
  plot.py       -- visualisation and summary
  template/metrics.py -- recall@k / mrr@k (shared, untouched)

Internal modes (normally you don't call these by hand):
    --worker --size N   run a single corpus size, append result to checkpoint
    --plot              regenerate plots from the existing results CSV

Outputs (all under results/):
    scaling_results.csv     final clean results table
    scaling_checkpoint.csv  per-(size, retriever) checkpoint — safe to resume
    experiment.log          full DEBUG log
    scaling_curves.png      4-panel degradation curves (via plot.py)
    fix_comparison.png      retriever comparison at the largest size (via plot.py)
"""
import argparse
import csv
import gc
import json
import logging
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "template"))
from metrics import evaluate
from retrievers import make_retriever, RETRIEVER_NAMES

# ── run version — change when switching experiments ────────────────────────────
# v1_baseline_broken_hybrid : original run (hybrid bug present, no reranker)
# v2_fixed                  : hybrid n_candidates fixed + cross-encoder reranker
RUN_VERSION = "v2_fixed"

# ── paths ────────────────────────────────────────────────────────────────────
CORPUS_CACHE    = Path("template/cache/corpus.json")
EMB_VECTORS     = Path("cache/embeddings.npy")
EMB_IDS         = Path("cache/embedding_ids.json")
QUERY_EMB_CACHE = Path("cache/query_embeddings.npy")
RESULTS_DIR     = Path("results")
RESULTS_CSV     = RESULTS_DIR / f"scaling_results_{RUN_VERSION}.csv"
CHECKPOINT_CSV  = RESULTS_DIR / f"scaling_checkpoint_{RUN_VERSION}.csv"
LOG_FILE        = RESULTS_DIR / f"experiment_{RUN_VERSION}.log"

# ── experiment config ──────────────────────────────────────────────────────────
CORPUS_SIZES    = [1_000, 10_000, 100_000, 300_000, 1_000_000]
SEED            = 42
TOP_K           = 10
N_TIMING_PASSES = 3
COOLDOWN_SEC    = 20   # pause between sizes so the OS can reclaim RAM
FIELDNAMES      = ["corpus_size", "retriever", "build_sec", "ram_delta_mb",
                   "recall@1", "recall@10", "mrr@10", "p50_ms", "p95_ms", "p99_ms"]


# ══ infrastructure ═══════════════════════════════════════════════════════════

def setup_logging(mode="a"):
    """Console at INFO, file at DEBUG. Workers append (mode='a')."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")

    file_handler = logging.FileHandler(LOG_FILE, mode=mode, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    log = logging.getLogger("benchmark")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    log.addHandler(file_handler)
    log.addHandler(console_handler)
    return log


def apply_laptop_limits():
    """Keep the laptop responsive: cap FAISS threads and lower process priority."""
    try:
        import faiss
        faiss.omp_set_num_threads(2)
    except Exception:
        pass
    try:
        p = psutil.Process()
        if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):   # Windows
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:                                                  # Linux/macOS
            p.nice(10)
    except Exception:
        pass


def ram_mb():
    return psutil.Process().memory_info().rss / 1024 ** 2


# ── checkpoint ─────────────────────────────────────────────────────────────────

def load_checkpoint():
    """Return (rows_done, done_keys) from the checkpoint CSV, or ([], set())."""
    if not CHECKPOINT_CSV.exists():
        return [], set()
    rows = []
    with open(CHECKPOINT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            row["corpus_size"] = int(row["corpus_size"])
            for col in ("recall@1", "recall@10", "mrr@10", "p50_ms", "p95_ms",
                        "p99_ms", "build_sec", "ram_delta_mb"):
                if col in row:
                    row[col] = float(row[col])
            rows.append(row)
    done_keys = {(r["corpus_size"], r["retriever"]) for r in rows}
    return rows, done_keys


def append_checkpoint(row):
    write_header = not CHECKPOINT_CSV.exists()
    with open(CHECKPOINT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_final_csv():
    """Consolidate the checkpoint into a clean, ordered results CSV for plot.py."""
    rows, _ = load_checkpoint()
    rows_sorted = sorted(rows, key=lambda r: (r["corpus_size"], r["retriever"]))
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows_sorted)
    return len(rows_sorted)


# ══ data loading ═════════════════════════════════════════════════════════════

def load_corpus_and_embeddings(log):
    log.info("Loading corpus from %s ...", CORPUS_CACHE)
    data     = json.load(open(CORPUS_CACHE))
    corpus   = data["corpus"]
    eval_set = data["eval_set"]
    log.info("  corpus  : %d docs", len(corpus))
    log.info("  queries : %d", len(eval_set))

    log.info("Loading embeddings (memory-mapped) from %s ...", EMB_VECTORS)
    vecs = np.load(EMB_VECTORS, mmap_mode="r")
    ids  = json.load(open(EMB_IDS))
    id_to_row = {doc_id: i for i, doc_id in enumerate(ids)}
    log.info("  vectors : shape=%s  dtype=%s", vecs.shape, vecs.dtype)

    missing = sum(1 for q in eval_set for rid in q["relevant_ids"] if rid not in id_to_row)
    if missing:
        log.warning("  %d relevant doc IDs not found in embeddings!", missing)
    else:
        log.info("  all relevant doc IDs present in embeddings")
    return corpus, eval_set, vecs, id_to_row


def get_query_embeddings(eval_set, log):
    if QUERY_EMB_CACHE.exists():
        log.info("Loading cached query embeddings from %s", QUERY_EMB_CACHE)
        return np.load(QUERY_EMB_CACHE)

    log.info("Embedding %d eval queries via OpenAI ...", len(eval_set))
    from embed import embed_queries   # lazy: only needed when cache is missing
    q_vecs = embed_queries([q["query"] for q in eval_set])
    QUERY_EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(QUERY_EMB_CACHE, q_vecs)
    log.info("  cached at %s", QUERY_EMB_CACHE)
    return q_vecs


def build_subset(corpus, vecs, id_to_row, eval_set, size, log):
    """Return (ids, vecs, texts) for exactly `size` docs: all relevant docs plus
    random distractors. Fixed seed keeps subsets reproducible and nested."""
    relevant_ids  = {rid for q in eval_set for rid in q["relevant_ids"]}
    relevant_docs = [d for d in corpus if d["id"] in relevant_ids]
    distractors   = [d for d in corpus if d["id"] not in relevant_ids]

    n_distractors = max(0, size - len(relevant_docs))
    if n_distractors + len(relevant_docs) < size:
        log.warning("  requested size=%d but only %d docs available",
                    size, n_distractors + len(relevant_docs))

    rng = random.Random(SEED)
    rng.shuffle(distractors)
    subset = relevant_docs + distractors[:n_distractors]
    rng.shuffle(subset)

    log.debug("  subset: %d relevant + %d distractors = %d total",
              len(relevant_docs), n_distractors, len(subset))

    subset_ids   = [d["id"]   for d in subset]
    subset_texts = [d["text"] for d in subset]

    # read mmap rows in ascending order (sequential I/O), then restore the shuffle
    rows        = [id_to_row[doc_id] for doc_id in subset_ids]
    sort_order  = np.argsort(rows)
    restore     = np.argsort(sort_order)
    sorted_rows = [rows[int(i)] for i in sort_order]

    log.debug("  reading %d rows from mmap (sorted for locality) ...", len(sorted_rows))
    sorted_vecs = np.array(vecs[sorted_rows], dtype=np.float32)
    subset_vecs = sorted_vecs[restore]
    return subset_ids, subset_vecs, subset_texts


# ══ per-retriever measurement ════════════════════════════════════════════════

def search_and_time(retriever, q_vecs, q_texts, log):
    latencies = []
    final_results = None
    for pass_idx in range(N_TIMING_PASSES):
        results = []
        for i, (qv, qt) in enumerate(zip(q_vecs, q_texts)):
            t0        = time.perf_counter()
            retrieved = retriever.search(qv, top_k=TOP_K, query_text=qt)
            elapsed   = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed)
            results.append(retrieved)
            log.debug("    pass %d  query %d  %.2fms  top1=%s",
                      pass_idx + 1, i, elapsed, retrieved[0] if retrieved else "-")
        final_results = results
    return final_results, latencies


def latency_stats(latencies_ms):
    arr = np.array(latencies_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def run_retriever(name, retriever, subset_ids, subset_vecs, subset_texts,
                  eval_set, q_vecs, q_texts, log):
    log.info("  [%s] building index ...", name)
    ram_before = ram_mb()
    t0         = time.perf_counter()
    build_done = threading.Event()

    def _heartbeat():
        while not build_done.wait(30):
            log.info("    [%s] still building ... %.0fs elapsed", name, time.perf_counter() - t0)

    threading.Thread(target=_heartbeat, daemon=True).start()
    retriever.build(subset_ids, subset_vecs, subset_texts)
    build_done.set()

    build_sec = time.perf_counter() - t0
    ram_delta = ram_mb() - ram_before
    log.info("    build done: %.1fs  RAM delta: +%.0f MB", build_sec, ram_delta)

    log.info("  [%s] searching (%d queries x %d passes) ...", name, len(q_vecs), N_TIMING_PASSES)
    retrieved, latencies = search_and_time(retriever, q_vecs, q_texts, log)

    metrics = evaluate(eval_set, retrieved, ks=(1, 10))
    lat     = latency_stats(latencies)
    log.info("  [%s] recall@1=%.2f%%  recall@10=%.2f%%  mrr@10=%.4f  p50=%.1fms  p95=%.1fms  p99=%.1fms",
             name, metrics["recall@1"] * 100, metrics["recall@10"] * 100, metrics["mrr@10"],
             lat["p50_ms"], lat["p95_ms"], lat["p99_ms"])

    for i, (q, ret) in enumerate(zip(eval_set, retrieved)):
        relevant = set(q["relevant_ids"])
        hit1  = ret[0] in relevant if ret else False
        hit10 = any(r in relevant for r in ret[:10])
        log.debug("    query %02d: hit@1=%s  hit@10=%s  query=%r", i, hit1, hit10, q["query"][:60])

    return {"build_sec": round(build_sec, 2), "ram_delta_mb": round(ram_delta, 1), **metrics, **lat}


# ══ worker: one corpus size in its own process ═══════════════════════════════

def run_worker(size):
    apply_laptop_limits()
    log = setup_logging(mode="a")
    log.info("")
    log.info("=" * 60)
    log.info("WORKER  corpus_size=%d  (pid=%d)", size, psutil.Process().pid)
    log.info("=" * 60)

    _, done_keys = load_checkpoint()
    pending = [r for r in RETRIEVER_NAMES if (size, r) not in done_keys]
    if not pending:
        log.info("  size=%d: all retrievers already done, nothing to do", size)
        return

    corpus, eval_set, vecs, id_to_row = load_corpus_and_embeddings(log)
    q_vecs  = get_query_embeddings(eval_set, log)
    q_texts = [q["query"] for q in eval_set]

    t_size = time.perf_counter()
    log.info("Building subset ...")
    subset_ids, subset_vecs, subset_texts = build_subset(
        corpus, vecs, id_to_row, eval_set, size, log)
    log.info("  subset ready: %d docs in %.1fs  shape=%s",
             len(subset_ids), time.perf_counter() - t_size, subset_vecs.shape)

    # corpus and mmap no longer needed once the subset is materialised
    del corpus, vecs, id_to_row
    gc.collect()

    for name in pending:
        log.info("")
        retriever = make_retriever(name)
        metrics = run_retriever(name, retriever, subset_ids, subset_vecs, subset_texts,
                                eval_set, q_vecs, q_texts, log)
        append_checkpoint({"corpus_size": size, "retriever": name, **metrics})
        log.info("  [checkpoint] saved (%s, %d)", name, size)
        del retriever
        gc.collect()
        log.debug("  [gc] RAM now: %.0f MB", ram_mb())

    log.info("  size=%d done in %.1fs", size, time.perf_counter() - t_size)


# ══ orchestrator: run every size, each in its own subprocess ══════════════════

def run_plots():
    """Consolidate checkpoint -> final CSV, then hand off to plot.py."""
    n = write_final_csv()
    if n == 0:
        print(f"No results in {CHECKPOINT_CSV} yet — nothing to plot.")
        return
    print(f"Wrote {RESULTS_CSV} ({n} rows)")
    import plot
    plot.main(csv_path=RESULTS_CSV)


def run_orchestrator():
    setup_logging(mode="w").info("RAG Scaling Benchmark — orchestrator start")
    print("RAG Scaling Benchmark — single-command run")
    print(f"Sizes : {CORPUS_SIZES}")
    print("Each size runs in its own subprocess (full RAM reclaim between sizes).")
    print("=" * 60)

    t_total = time.perf_counter()
    for size in CORPUS_SIZES:
        print(f"\n{'='*60}\n  size={size:,}\n{'='*60}")
        t0 = time.perf_counter()
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--size", str(size)],
            check=False,
        )
        if result.returncode != 0:
            print(f"\n[ERROR] size={size:,} exited with code {result.returncode}. "
                  f"See {LOG_FILE}. Re-running benchmark resumes from checkpoint.")
            sys.exit(1)
        print(f"  size={size:,} done in {(time.perf_counter()-t0)/60:.1f} min")
        if size != CORPUS_SIZES[-1]:
            print(f"  cooldown {COOLDOWN_SEC}s (let OS reclaim RAM) ...")
            time.sleep(COOLDOWN_SEC)

    print(f"\nAll sizes done in {(time.perf_counter()-t_total)/60:.1f} min total.")
    print("=" * 60)
    run_plots()


# ══ entrypoint ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RAG scaling benchmark — run engine.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--plot", action="store_true",
                        help="Only regenerate plots from existing results.")
    args = parser.parse_args()

    if args.worker:
        if args.size is None:
            parser.error("--worker requires --size N")
        run_worker(args.size)
    elif args.plot:
        run_plots()
    else:
        run_orchestrator()


if __name__ == "__main__":
    main()