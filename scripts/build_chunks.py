"""Cut the 84 parsed FinanceBench documents into chunks.

Input:  data/processed/docling/<doc_name>.json   (made by parse_docling.py)
Output: data/processed/chunks_bge.jsonl          (one line per chunk)

Every search method (BM25, dense, hybrid) uses exactly these chunks.

Run from the project root, with the virtual environment active:
    python scripts/build_chunks.py
"""

import json
import time
from pathlib import Path

import pandas as pd
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCLING_DIR = PROJECT_ROOT / "data" / "processed" / "docling"
DOC_INFO_FILE = (
    PROJECT_ROOT / "data" / "financebench" / "data" / "financebench_document_information.jsonl"
)
OUT_FILE = PROJECT_ROOT / "data" / "processed" / "chunks_bge.jsonl"

MODEL_NAME = "BAAI/bge-base-en-v1.5"
MODEL_LIMIT = 512  # the model silently ignores everything after this
MAX_TOKENS = 480  # our choice: leaves room for our header, [CLS] and [SEP]


class TableAsGrid(ChunkingSerializerProvider):
    """Write tables as rows with |, not as one sentence per number."""

    def get_serializer(self, doc):
        return ChunkingDocSerializer(
            doc=doc,
            table_serializer=MarkdownTableSerializer(),
            params=MarkdownParams(compact_tables=True),
        )


def get_pages(chunk):
    """Pages of a chunk, counted from 0 like FinanceBench (Docling counts from 1)."""
    return sorted({prov.page_no - 1 for item in chunk.meta.doc_items for prov in item.prov})


def main():
    doc_info = pd.read_json(DOC_INFO_FILE, lines=True).set_index("doc_name")
    paths = sorted(DOCLING_DIR.glob("*.json"))
    print(f"Documents to cut: {len(paths)}\n", flush=True)

    tokenizer = HuggingFaceTokenizer.from_pretrained(MODEL_NAME, max_tokens=MAX_TOKENS)
    chunker = HybridChunker(
        tokenizer=tokenizer, merge_peers=True, serializer_provider=TableAsGrid()
    )

    rows = []
    start = time.perf_counter()
    for i, path in enumerate(paths, start=1):
        doc_name = path.stem
        info = doc_info.loc[doc_name]
        header = f"{info['company']} | {info['doc_type']} | {info['doc_period']}"
        doc = DoclingDocument.load_from_json(path)

        n_before = len(rows)
        for number, chunk in enumerate(chunker.chunk(dl_doc=doc)):
            text = header + "\n" + chunker.contextualize(chunk=chunk)
            rows.append({
                "chunk_id": f"{doc_name}_{number:04d}",
                "doc_name": doc_name,
                "pages": get_pages(chunk),
                "n_tokens": len(tokenizer.tokenizer(text)["input_ids"]),
                "text": text,
            })
        print(f"[{i}/{len(paths)}] {doc_name}: {len(rows) - n_before} chunks", flush=True)

    # Write to a temporary file first, so a stopped run never leaves half a file behind
    tmp_file = OUT_FILE.with_suffix(".jsonl.tmp")
    with tmp_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_file.replace(OUT_FILE)

    chunks = pd.DataFrame(rows)
    print(f"\nDone in {(time.perf_counter() - start) / 60:.1f} min. Saved to {OUT_FILE}")
    print(f"Documents: {chunks['doc_name'].nunique()}")
    print(f"Chunks: {len(chunks)}")
    print(f"Tokens: smallest {chunks['n_tokens'].min()}, median {chunks['n_tokens'].median():.0f}, "
          f"largest {chunks['n_tokens'].max()}")
    print(f"Over {MODEL_LIMIT} tokens: {(chunks['n_tokens'] > MODEL_LIMIT).sum()}")
    print(f"Under 50 tokens: {(chunks['n_tokens'] < 50).sum()}")
    print(f"Without a page: {(chunks['pages'].apply(len) == 0).sum()}")
    print(f"Duplicate chunk ids: {chunks['chunk_id'].duplicated().sum()}")


if __name__ == "__main__":
    main()
