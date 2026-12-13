"""Parse every FinanceBench document that has questions with Docling.

One JSON file per document is saved in data/processed/docling/.
Documents that are already saved are skipped, so the script can be stopped
and started again: it continues where it stopped.

Run from the project root, with the virtual environment active:
    caffeinate -i python scripts/parse_docling.py
"""

import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from docling.document_converter import DocumentConverter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FB_DIR = PROJECT_ROOT / "data" / "financebench"
PDF_DIR = FB_DIR / "pdfs"
QUESTIONS_FILE = FB_DIR / "data" / "financebench_open_source.jsonl"

OUT_DIR = PROJECT_ROOT / "data" / "processed" / "docling"
TIMING_FILE = OUT_DIR / "_timing.csv"  # one line per document: pages, seconds, status


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # The documents we use: only those that have at least one question (84)
    questions = pd.read_json(QUESTIONS_FILE, lines=True)
    doc_names = sorted(questions["doc_name"].unique())

    missing = [name for name in doc_names if not (PDF_DIR / f"{name}.pdf").exists()]
    if missing:
        print("Missing PDF files, these will be skipped:", missing)

    todo = [
        name for name in doc_names
        if name not in missing and not (OUT_DIR / f"{name}.json").exists()
    ]
    print(f"Documents with questions: {len(doc_names)}")
    print(f"Already parsed: {len(doc_names) - len(missing) - len(todo)}")
    print(f"To parse now: {len(todo)}\n", flush=True)

    if not TIMING_FILE.exists():
        TIMING_FILE.write_text("doc_name,pages,seconds,status,finished_at\n")

    converter = DocumentConverter()  # same default settings as in 05_parsing.ipynb
    total_start = time.perf_counter()

    for i, name in enumerate(todo, start=1):
        start = time.perf_counter()
        try:
            result = converter.convert(PDF_DIR / f"{name}.pdf")
            doc_dict = result.document.export_to_dict()
            n_pages = len(result.document.pages)
            status = str(result.status.value)
        except Exception as error:  # one broken PDF must not stop the whole run
            print(f"[{i}/{len(todo)}] {name}: FAILED ({error})", flush=True)
            with TIMING_FILE.open("a") as f:
                f.write(f"{name},0,0,failed,{datetime.now():%Y-%m-%d %H:%M}\n")
            continue
        seconds = time.perf_counter() - start

        # Write to a temporary file first and rename at the end:
        # if the script stops while writing, no half-written file is left behind.
        tmp_path = OUT_DIR / f"{name}.json.tmp"
        with tmp_path.open("w") as f:
            json.dump(doc_dict, f)
        tmp_path.rename(OUT_DIR / f"{name}.json")

        with TIMING_FILE.open("a") as f:
            f.write(f"{name},{n_pages},{seconds:.1f},{status},{datetime.now():%Y-%m-%d %H:%M}\n")

        elapsed_min = (time.perf_counter() - total_start) / 60
        print(
            f"[{i}/{len(todo)}] {name}: {n_pages} pages in {seconds:.0f} s "
            f"({seconds / max(n_pages, 1):.2f} s/page) | {status} | total {elapsed_min:.0f} min",
            flush=True,
        )

    print(f"\nDone in {(time.perf_counter() - total_start) / 60:.0f} min.")


if __name__ == "__main__":
    main()
