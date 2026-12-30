"""Check of label 2 without human judgement: how many words of each question
also appear on the correct pages?

Nobody chooses a key term here. All remaining words of the question count the same.
Removed first, with the same fixed rules for every question: instructions about the format
or about where to look, common words, the company name, and years.

Output: experiments/08_word_overlap.csv, and a comparison with our labels.

Run from the project root, with the virtual environment active:
    python scripts/word_overlap.py
"""

import re

import pandas as pd

from label_wording import CHUNKS_FILE, LABELS_FILE, PROJECT_ROOT, QUESTIONS_FILE, same_root, words

OUT_FILE = PROJECT_ROOT / "experiments" / "08_word_overlap.csv"

# A sentence that starts like this is an instruction, not part of the question
INSTRUCTION = re.compile(
    r"^(answer|round|give|calculate (what|\(or)|compute or|please|address|base your|approach|"
    r"respond|provide|assume|we (need|want)|you are|if .*(metric|ratio|margin|management|costs)"
    r".*(state|then)|here's the question$)", re.I)
# Everything before the actual question, for example "Based on the balance sheet, what is ..."
LEAD_IN = re.compile(
    r"^(assume|based on|basing|by (drawing|using)|considering|in agreement|taking into|"
    r"according to|using|when primarily|we need|we want|you are|answer the|please answer|"
    r"here's the question).*?[,:] (?=(what|how|is|does|address)\b)", re.I)

COMMON_WORDS = set(
    "what which who how much many is are was were does did do has have had be been its it their "
    "there this that these those as at if then with between among than any other please into we "
    "you your our only not can could would will should while about during s us usd million "
    "millions billion billions fy year end question answer defined define".split())
SHORT_COMPANY_NAMES = {"jnj", "jpm", "amex", "mgm", "footlocker", "square"}


def clean(question):
    """The question without instructions."""
    question = " ".join(question.split())
    kept = []
    for sentence in re.split(r"(?<=[.?;])\s+", question):
        sentence = LEAD_IN.sub("", sentence)
        if not INSTRUCTION.match(sentence):
            kept.append(re.sub(r"\([^)]*(units of|in USD|decimal)[^)]*\)", "", sentence))
    return " ".join(kept)


def main():
    labels = pd.read_csv(LABELS_FILE, keep_default_na=False, dtype=str)
    questions = pd.read_json(QUESTIONS_FILE, lines=True).set_index("financebench_id")
    chunks = pd.read_json(CHUNKS_FILE, lines=True)
    chunks_of = {name: group for name, group in chunks.groupby("doc_name")}

    rows = []
    for question_id in labels["question_id"]:
        question = questions.loc[question_id]
        correct_pages = {item["evidence_page_num"] for item in question["evidence"]}
        doc = chunks_of[question["doc_name"]]
        correct = doc[doc["pages"].apply(lambda pages: bool(correct_pages & set(pages)))]
        # The first line is our own header (company | type | year), so it is left out
        page = set(words("\n".join(text.split("\n", 1)[1] for text in correct["text"])))

        company = set(words(question["company"])) | SHORT_COMPANY_NAMES
        cleaned = clean(question["question"])
        question_words = [
            w for w in dict.fromkeys(words(cleaned))
            if w not in COMMON_WORDS and w not in company and not w.isdigit() and len(w) > 1
        ]
        found = [w for w in question_words if any(same_root(w, p) for p in page)]
        rows.append({
            "question_id": question_id,
            "cleaned_question": cleaned,
            "found": " ".join(found),
            "not_found": " ".join(w for w in question_words if w not in found),
            "overlap": round(len(found) / len(question_words), 3),
        })

    overlap = pd.DataFrame(rows)
    overlap.to_csv(OUT_FILE, index=False)

    overlap["wording"] = labels["wording"]
    median = overlap["overlap"].median()
    overlap["computer"] = overlap["overlap"].gt(median).map({True: "many", False: "few"})
    print("Overlap by our label:")
    print(overlap.groupby("wording")["overlap"].agg(["count", "mean", "median"]).round(2))
    print(f"\nMedian overlap of all questions: {median:.2f} (above = many, otherwise few)")
    print(pd.crosstab(overlap["wording"], overlap["computer"]))
    same = ((overlap["wording"] == "exact") == (overlap["computer"] == "many")).sum()
    print(f"\nSame group in both ways: {same} of {len(overlap)} ({same / len(overlap):.0%})")


if __name__ == "__main__":
    main()
