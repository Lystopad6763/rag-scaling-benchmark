"""
Embedding via OpenAI text-embedding-3-small (1536d).

Key differences vs local bge model:
  - No query/document prefix asymmetry — OpenAI handles this internally.
  - API calls are batched (up to 512 texts per request) with automatic retry on rate limits.
  - Throughput is network-bound, not CPU-bound — expect 5K-15K passages/sec depending on plan.

Environment: OPENAI_API_KEY must be set in .env (loaded automatically via load_dotenv).
"""
import os
import time
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "text-embedding-3-small"
EMBEDDING_DIM = 1536
BATCH_SIZE = 512  # OpenAI supports up to 2048 per request; 512 is safe for long passages


def _get_client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY")
    if not key or key == "your_openai_key_here":
        raise RuntimeError("OPENAI_API_KEY not set — paste your key into .env")
    # timeout=30: kill hung requests after 30s (was 60 — shorter = faster failure + retry)
    # max_retries=5: auto-retry on rate limits and transient network errors
    return OpenAI(api_key=key, timeout=30.0, max_retries=5)


def _embed_batch(client: OpenAI, texts: list[str]) -> tuple[np.ndarray, int]:
    """Single API call for one batch. Returns (vectors (N, 1536) float32, tokens_used)."""
    response = client.embeddings.create(model=MODEL_NAME, input=texts)
    vecs = np.array([item.embedding for item in response.data], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms), response.usage.total_tokens


def embed_passages(texts: list[str],
                   batch_size: int = BATCH_SIZE,
                   show_progress: bool = True) -> tuple[np.ndarray, float]:
    """
    Embed documents. Returns (vectors (N, 1536) float32, throughput passages/sec).
    Batches automatically; prints progress when show_progress=True.
    """
    client = _get_client()
    all_vecs: list[np.ndarray] = []
    t0 = time.perf_counter()

    for start in range(0, len(texts), batch_size):
        batch = texts[start: start + batch_size]
        vecs_batch, _ = _embed_batch(client, batch)
        all_vecs.append(vecs_batch)
        if show_progress:
            done = min(start + batch_size, len(texts))
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed > 0 else 0
            print(f"  embedded {done:,}/{len(texts):,}  |  {rate:,.0f} passages/sec", end="\r")

    if show_progress:
        print()  # newline after the \r progress line

    elapsed = time.perf_counter() - t0
    throughput = len(texts) / elapsed if elapsed > 0 else 0.0
    return np.vstack(all_vecs), throughput


def embed_queries(texts: list[str]) -> np.ndarray:
    """
    Embed queries. Same model and normalisation as embed_passages —
    no prefix needed (OpenAI handles query/doc symmetry internally).
    Returns (N, 1536) float32.
    """
    client = _get_client()
    vecs, _ = _embed_batch(client, texts)
    return vecs


if __name__ == "__main__":
    print(f"Model : {MODEL_NAME}  |  dim={EMBEDDING_DIM}")

    docs = [
        "The cat sits on the mat.",
        "Dogs are loyal animals.",
        "Python is a programming language.",
    ]
    vecs, tput = embed_passages(docs, show_progress=False)
    print(f"passages : shape={vecs.shape}  |  throughput={tput:.1f} passages/sec")

    q = embed_queries(["what pets are loyal?"])
    print(f"query    : shape={q.shape}")

    sims = vecs @ q[0]
    print(f"similarities : {sims.round(3)}  (expect highest for 'Dogs are loyal')")