"""Turn every chunk into an embedding (768 numbers) with bge-base.

Input:  data/processed/chunks_bge.jsonl           (made by build_chunks.py)
Output: data/processed/embeddings_bge.npy         (row i = chunk in line i)
        data/processed/embeddings_bge_info.json   (time, device, chunk file fingerprint)

Only the dense and the hybrid methods need this step. BM25 does not.

Run from the project root, with the virtual environment active:
    python scripts/build_embeddings.py --test                (500 chunks, saves nothing)
    caffeinate -i python scripts/build_embeddings.py         (all chunks)
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks_bge.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_bge.npy"
INFO_FILE = PROCESSED_DIR / "embeddings_bge_info.json"

MODEL_NAME = "BAAI/bge-base-en-v1.5"
BATCH_SIZE = 32  # chunks given to the model together; affects speed, not meaning
TEST_SIZE = 500


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="time a small sample, save nothing")
    args = parser.parse_args()

    chunks = pd.read_json(CHUNKS_FILE, lines=True)
    n_all = len(chunks)
    if args.test:
        # A random sample, because chunk lengths differ a lot between documents
        chunks = chunks.sample(TEST_SIZE, random_state=42)
    texts = chunks["text"].tolist()

    model = SentenceTransformer(MODEL_NAME)  # the first run downloads it (~440 MB)
    print(f"Running on: {model.device} | the model reads up to {model.max_seq_length} tokens")
    print(f"Chunks to embed: {len(texts)} of {n_all}\n", flush=True)
    model.encode(texts[:BATCH_SIZE])  # warm-up, so the start-up time is not measured

    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,  # every list gets length 1
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    seconds = time.perf_counter() - start

    lengths = np.linalg.norm(embeddings, axis=1)
    print(f"\nShape: {embeddings.shape}")
    print(f"Lengths after normalization: {lengths.min():.4f} to {lengths.max():.4f}")
    print(f"Bad numbers (NaN or infinite): {(~np.isfinite(embeddings)).sum()}")
    print(f"Time: {seconds / 60:.1f} min ({seconds / len(texts) * 1000:.1f} ms per chunk)")

    if args.test:
        print(f"Estimate for all {n_all} chunks: {seconds / len(texts) * n_all / 60:.0f} min")
        print("Test run: nothing was saved.")
        return

    np.save(EMBEDDINGS_FILE, embeddings)
    info = {
        "model": MODEL_NAME,
        "chunks": len(texts),
        "dimensions": embeddings.shape[1],
        "seconds": round(seconds, 1),
        "device": str(model.device),
        "batch_size": BATCH_SIZE,
        # If the chunks change, this no longer matches and the embeddings must be rebuilt
        "chunks_sha256": hashlib.sha256(CHUNKS_FILE.read_bytes()).hexdigest(),
    }
    INFO_FILE.write_text(json.dumps(info, indent=2))
    print(f"Saved: {EMBEDDINGS_FILE.name} ({EMBEDDINGS_FILE.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
