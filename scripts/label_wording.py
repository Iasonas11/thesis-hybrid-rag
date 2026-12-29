"""Label 2 of every question: does it use the words of the document?

A person fills in two columns of experiments/08_question_labels.csv:
    type        synthesis / numeric / text
    key_terms   the main term(s) of the question, separated by ;

This script looks for the key terms in the chunks of the correct pages and fills in:
    wording     exact       every key term is there (at most one word in between)
                paraphrase  at least one key term is missing
    found       how many key terms were found, for example "2 of 3"
    missing     the key terms that were not found

Two words count as the same if they have the same root (cyclical, cyclicality).
No search method and no search result is used here.

Run from the project root, with the virtual environment active:
    python scripts/label_wording.py
"""

import os
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_FILE = PROJECT_ROOT / "experiments" / "08_question_labels.csv"
CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "chunks_bge.jsonl"
QUESTIONS_FILE = (
    PROJECT_ROOT / "data" / "financebench" / "data" / "financebench_open_source.jsonl"
)

STOPWORDS = {"a", "an", "and", "by", "for", "from", "in", "of", "on", "or", "the", "to"}


def words(text):
    """Lowercase words without stopwords. Keeps short forms like PP&E together."""
    text = text.lower().replace("u.s.", "us").replace("’", "'")
    return [w for w in re.findall(r"[a-z]+(?:&[a-z]+)+|[a-z]+|\d+", text) if w not in STOPWORDS]


def same_root(a, b):
    """Long words may have different endings, short words only a different plural."""
    if a == b or a + "s" == b or b + "s" == a:
        return True
    prefix = len(os.path.commonprefix([a, b]))
    longest = max(len(a), len(b))
    return prefix >= 5 and prefix >= 0.7 * longest and longest - prefix <= 4


def has_phrase(term, page):
    """All words of the term, in the same order, with at most one other word between them.
    "operating margin" is found in "operating income margin"."""
    def rest_follows(k, position):
        if k == len(term):
            return True
        return any(
            same_root(term[k], page[j]) and rest_follows(k + 1, j)
            for j in range(position + 1, min(position + 3, len(page)))
        )

    return any(same_root(term[0], word) and rest_follows(1, i) for i, word in enumerate(page))


def main():
    labels = pd.read_csv(LABELS_FILE, keep_default_na=False, dtype=str)
    questions = pd.read_json(QUESTIONS_FILE, lines=True).set_index("financebench_id")
    chunks = pd.read_json(CHUNKS_FILE, lines=True)
    chunks_of = {name: group for name, group in chunks.groupby("doc_name")}

    for i, row in labels.iterrows():
        question = questions.loc[row["question_id"]]
        correct_pages = {item["evidence_page_num"] for item in question["evidence"]}
        doc = chunks_of[question["doc_name"]]
        correct = doc[doc["pages"].apply(lambda pages: bool(correct_pages & set(pages)))]
        # The first line is our own header (company | type | year), so it is left out
        page = words("\n".join(text.split("\n", 1)[1] for text in correct["text"]))

        terms = [t.strip() for t in row["key_terms"].split(";")]
        missing = [t for t in terms if not has_phrase(words(t), page)]
        labels.loc[i, "wording"] = "paraphrase" if missing else "exact"
        labels.loc[i, "found"] = f"{len(terms) - len(missing)} of {len(terms)}"
        labels.loc[i, "missing"] = "; ".join(missing)

    labels.to_csv(LABELS_FILE, index=False)
    print("Type:   ", labels["type"].value_counts().to_dict())
    print("Wording:", labels["wording"].value_counts().to_dict())
    print(pd.crosstab(labels["type"], labels["wording"]))


if __name__ == "__main__":
    main()
