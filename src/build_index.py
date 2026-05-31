"""
One-time script: embed the full cached corpus and save vectors to disk.

Run once:
    python src/build_index.py

Outputs:
    cache/embeddings.npy        — float32 array (N, 1536)
    cache/embedding_ids.json    — list of doc ids in the same row order

Checkpointing: saves progress every CHECKPOINT_EVERY docs.
If the script crashes or hangs, restart it — it will resume from the last checkpoint.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from embed import _get_client, _embed_batch, BATCH_SIZE

CORPUS_CACHE       = Path("template/cache/corpus.json")
EMB_VECTORS        = Path("cache/embeddings.npy")
EMB_IDS            = Path("cache/embedding_ids.json")
CHECKPOINT_VECTORS = Path("cache/embeddings_checkpoint.npy")
CHECKPOINT_IDS     = Path("cache/embedding_ids_checkpoint.json")
CHECKPOINT_EVERY   = 100_000  # save progress every 100K docs


def load_checkpoint() -> tuple[list[np.ndarray], list[str], int]:
    """Load partial progress if a checkpoint exists. Returns (vecs_so_far, ids_so_far, start_idx)."""
    if CHECKPOINT_VECTORS.exists() and CHECKPOINT_IDS.exists():
        print("Checkpoint found — resuming from saved progress...")
        vecs = np.load(CHECKPOINT_VECTORS)
        ids  = json.load(open(CHECKPOINT_IDS))
        print(f"  Resuming from doc {len(ids):,}")
        return [vecs], ids, len(ids)
    return [], [], 0


def save_checkpoint(vecs_chunks: list[np.ndarray], ids: list[str]) -> None:
    merged = np.vstack(vecs_chunks)
    CHECKPOINT_VECTORS.parent.mkdir(parents=True, exist_ok=True)
    np.save(CHECKPOINT_VECTORS, merged)
    json.dump(ids, open(CHECKPOINT_IDS, "w"))
    print(f"\n  [checkpoint] saved {len(ids):,} docs")


def main():
    print("Loading corpus from cache...")
    data = json.load(open(CORPUS_CACHE))
    corpus = data["corpus"]
    total = len(corpus)
    print(f"  {total:,} documents")

    vecs_chunks, ids_done, start_idx = load_checkpoint()
    client = _get_client()

    texts_all = [doc["text"] for doc in corpus]
    ids_all   = [doc["id"]   for doc in corpus]

    print(f"Embedding {total - start_idx:,} remaining docs (~{(total - start_idx) / 215 / 60:.0f} min)...")
    t0 = time.perf_counter()
    next_checkpoint = start_idx + CHECKPOINT_EVERY

    # Token-based rate limiter: track tokens used per 60-second window
    TPM_LIMIT     = 950_000   # 95% of 1M — leave a safety margin
    window_start  = time.perf_counter()
    window_tokens = 0

    for start in range(start_idx, total, BATCH_SIZE):
        batch_texts = texts_all[start: start + BATCH_SIZE]
        batch_ids   = ids_all  [start: start + BATCH_SIZE]

        vecs_batch, tokens_used = _embed_batch(client, batch_texts)
        vecs_chunks.append(vecs_batch)
        ids_done.extend(batch_ids)

        # rate limiting: count tokens in current 60s window
        window_elapsed = time.perf_counter() - window_start
        if window_elapsed >= 60:
            # new window — reset counter
            window_start  = time.perf_counter()
            window_tokens = 0
        window_tokens += tokens_used
        if window_tokens >= TPM_LIMIT:
            # used up this window → sleep until it resets
            sleep_for = max(0, 61 - (time.perf_counter() - window_start))
            print(f"\n  [rate limit] used {window_tokens:,} tokens — sleeping {sleep_for:.1f}s")
            time.sleep(sleep_for)
            window_start  = time.perf_counter()
            window_tokens = 0

        done = len(ids_done)
        elapsed = time.perf_counter() - t0
        rate = (done - start_idx) / elapsed if elapsed > 0 else 0
        print(f"  embedded {done:,}/{total:,}  |  {rate:,.0f} passages/sec", end="\r")

        if done >= next_checkpoint:
            save_checkpoint(vecs_chunks, ids_done)
            # merge chunks into one to keep memory flat
            vecs_chunks = [np.vstack(vecs_chunks)]
            next_checkpoint += CHECKPOINT_EVERY

    print()  # newline after \r
    print(f"Done. Total throughput: {(total - start_idx) / (time.perf_counter() - t0):.1f} passages/sec")

    final_vecs = np.vstack(vecs_chunks)
    EMB_VECTORS.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_VECTORS, final_vecs)
    json.dump(ids_done, open(EMB_IDS, "w"))

    # clean up checkpoint files
    CHECKPOINT_VECTORS.unlink(missing_ok=True)
    CHECKPOINT_IDS.unlink(missing_ok=True)

    print(f"Saved vectors : {EMB_VECTORS}  shape={final_vecs.shape}")
    print(f"Saved ids     : {EMB_IDS}  ({len(ids_done):,} entries)")
    print(f"Tip: load with np.load('{EMB_VECTORS}', mmap_mode='r') to avoid loading 6 GB into RAM at once")


if __name__ == "__main__":
    main()