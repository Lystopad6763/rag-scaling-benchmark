"""
Verify that embeddings.npy rows match embedding_ids.json order.

Re-embeds 10 random documents and compares with stored vectors.
Similarity ≈ 1.0 means correct order; < 0.99 means something is wrong.
"""
import json
import random
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from embed import _get_client, _embed_batch

CACHE_DIR = Path("cache")
CORPUS    = Path("template/cache/corpus.json")
N_SAMPLES = 10
SEED      = 42


def main():
    print("Loading embeddings index...")
    vecs = np.load(CACHE_DIR / "embeddings.npy", mmap_mode="r")
    ids  = json.load(open(CACHE_DIR / "embedding_ids.json"))
    print(f"  vectors : {vecs.shape}")
    print(f"  ids     : {len(ids):,}")

    print("Loading corpus...")
    corpus = json.load(open(CORPUS))["corpus"]
    id_to_text = {doc["id"]: doc["text"] for doc in corpus}
    print(f"  corpus  : {len(corpus):,} docs")

    rng = random.Random(SEED)
    sample_indices = rng.sample(range(len(ids)), N_SAMPLES)

    sample_ids   = [ids[i]   for i in sample_indices]
    sample_texts = [id_to_text[sid] for sid in sample_ids]
    stored_vecs  = np.array([vecs[i] for i in sample_indices])  # (N, 1536)

    print(f"\nRe-embedding {N_SAMPLES} random docs to verify order...")
    client = _get_client()
    fresh_vecs, _ = _embed_batch(client, sample_texts)           # (N, 1536)

    similarities = (stored_vecs * fresh_vecs).sum(axis=1)        # dot = cosine (L2-normalised)

    print(f"\n{'idx':>8}  {'doc_id':>12}  {'similarity':>12}  status")
    print("-" * 52)
    all_ok = True
    for i, (idx, sid, sim) in enumerate(zip(sample_indices, sample_ids, similarities)):
        ok = sim >= 0.99
        if not ok:
            all_ok = False
        status = "✅ OK" if ok else "❌ MISMATCH"
        print(f"{idx:>8}  {sid:>12}  {sim:>12.6f}  {status}")

    print()
    if all_ok:
        print("✅ All similarities ≥ 0.99 — embeddings are in the correct order.")
    else:
        print("❌ Some similarities < 0.99 — ORDER IS WRONG. Do not proceed.")


if __name__ == "__main__":
    main()