"""Load the chunks and their embeddings into OpenSearch, in three separate indexes.

    chunks_bm25_standard   text, BM25, standard analyzer
    chunks_bm25_english    text, BM25, english analyzer (stemming, stopwords)
    chunks_dense           embeddings, HNSW

They are separate so that the cost of every method can be measured on its own.
The hybrid method uses one BM25 index together with the dense index.

Input:  data/processed/chunks_bge.jsonl, embeddings_bge.npy, embeddings_bge_info.json
Output: the three indexes, and experiments/07_index_costs.csv (time and disk size)

Run from the project root, with Docker open and the virtual environment active:
    docker compose up -d
    python scripts/index_chunks.py

Every run deletes and rebuilds these three indexes (no other index is touched).
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from opensearchpy import OpenSearch, helpers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks_bge.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings_bge.npy"
INFO_FILE = PROCESSED_DIR / "embeddings_bge_info.json"
COSTS_FILE = PROJECT_ROOT / "experiments" / "07_index_costs.csv"

# Fields that every index has. They are used to check the results, not to search.
COMMON_FIELDS = {
    "doc_name": {"type": "keyword"},
    "pages": {"type": "integer"},  # a list, counted from 0
}


def bm25_index(analyzer):
    """Settings of a BM25 index. The analyzer decides when two words are the same."""
    return {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 0,  # one computer: no copies
                "similarity": {"bm25_thesis": {"type": "BM25", "k1": 1.2, "b": 0.75}},
            }
        },
        "mappings": {
            "properties": {
                **COMMON_FIELDS,
                "text": {"type": "text", "analyzer": analyzer, "similarity": "bm25_thesis"},
            }
        },
    }


def dense_index(dimension):
    """Settings of the dense index: a network of neighbours (HNSW)."""
    return {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "knn": True,
                "knn.algo_param.ef_search": 100,
                "knn.advanced.approximate_threshold": 0,  # always build the HNSW network
            }
        },
        "mappings": {
            "properties": {
                **COMMON_FIELDS,
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dimension,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "faiss",
                        "parameters": {"m": 16, "ef_construction": 100},
                    },
                },
            }
        },
    }


def build_index(client, name, body, rows, make_fields):
    """Create one index, load all chunks into it, and measure time and size."""
    client.indices.delete(index=name, ignore_unavailable=True)
    client.indices.create(index=name, body=body)

    actions = (
        {
            "_index": name,
            "_id": row["chunk_id"],  # the same id in all indexes, so hybrid can match them
            "_source": {"doc_name": row["doc_name"], "pages": row["pages"], **make_fields(i, row)},
        }
        for i, row in enumerate(rows)
    )

    start = time.perf_counter()
    helpers.bulk(client, actions, chunk_size=500, request_timeout=300)
    client.indices.refresh(index=name)
    load_seconds = time.perf_counter() - start

    # Put everything in one segment, so all methods are compared in the same tidy state
    start = time.perf_counter()
    client.indices.forcemerge(index=name, max_num_segments=1, request_timeout=1800)
    client.indices.refresh(index=name)
    merge_seconds = time.perf_counter() - start

    count = client.count(index=name)["count"]
    if count != len(rows):
        raise RuntimeError(f"{name}: expected {len(rows)} chunks, found {count}")
    stats = client.indices.stats(index=name)["indices"][name]["primaries"]
    result = {
        "index": name,
        "chunks": count,
        "load_seconds": round(load_seconds, 1),
        "merge_seconds": round(merge_seconds, 1),
        "size_mb": round(stats["store"]["size_in_bytes"] / 1e6, 1),
        "segments": stats["segments"]["count"],
    }
    print(result, flush=True)
    return result


def main():
    # The embeddings are matched to the chunks only by their order, so check that first
    info = json.loads(INFO_FILE.read_text())
    if info["chunks_sha256"] != hashlib.sha256(CHUNKS_FILE.read_bytes()).hexdigest():
        raise SystemExit("The chunks changed after the embeddings were made. "
                         "Run scripts/build_embeddings.py again.")

    rows = pd.read_json(CHUNKS_FILE, lines=True).to_dict("records")
    embeddings = np.load(EMBEDDINGS_FILE)
    print(f"Chunks: {len(rows)} | embeddings: {embeddings.shape}")

    client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}])
    if not client.ping():
        raise SystemExit("OpenSearch does not answer. Open Docker and run: docker compose up -d")
    print("OpenSearch:", client.info()["version"]["number"], "\n")

    costs = [
        build_index(client, "chunks_bm25_standard", bm25_index("standard"), rows,
                    lambda i, row: {"text": row["text"]}),
        build_index(client, "chunks_bm25_english", bm25_index("english"), rows,
                    lambda i, row: {"text": row["text"]}),
        build_index(client, "chunks_dense", dense_index(embeddings.shape[1]), rows,
                    lambda i, row: {"embedding": embeddings[i].tolist()}),
    ]
    pd.DataFrame(costs).to_csv(COSTS_FILE, index=False)
    print(f"\nSaved: {COSTS_FILE.name}")

    # Quick check 1: BM25 on the question we calculated by hand
    question = "Did AMD report customer concentration in FY22?"
    print(f"\nBM25 standard, question: {question}")
    hits = client.search(index="chunks_bm25_standard", body={
        "size": 3, "query": {"match": {"text": question}}, "_source": False})["hits"]["hits"]
    for hit in hits:
        print(f"  {hit['_score']:.2f}  {hit['_id']}")

    # Quick check 2: a chunk searched with its own embedding must find itself first
    chunk_id = "AMD_2022_10K_0032"
    position = [row["chunk_id"] for row in rows].index(chunk_id)
    print(f"\nDense, closest to {chunk_id}:")
    hits = client.search(index="chunks_dense", body={
        "size": 3, "_source": False,
        "query": {"knn": {"embedding": {"vector": embeddings[position].tolist(), "k": 3}}},
    })["hits"]["hits"]
    for hit in hits:
        print(f"  {hit['_score']:.2f}  {hit['_id']}")


if __name__ == "__main__":
    main()
