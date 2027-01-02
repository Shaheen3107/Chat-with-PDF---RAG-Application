"""
Retrieval evaluation - does the search find the RIGHT chunk?

For each question in retrieval_questions.json we know a "gold" phrase that appears in the
chunk holding the answer. A search counts as a hit if one of the chunks it returns contains
that phrase. This tests ONLY the search (no Groq, no answers), so it is free and fast.

Numbers printed for each search mode:
  Hit@1  - the right chunk was the first result
  Hit@3  - the right chunk was in the first 3 results
  Hit@6  - the right chunk was anywhere in the results (6 are returned)
  MRR    - 1 for rank 1, 0.5 for rank 2, 0.33 for rank 3 ... 0 if missed (higher is better)

Run:   python retrieval_eval.py
Needs: the two document files in the "documents" folder (names in DOCUMENTS below).
       The first run downloads the reranking model (about 90 MB).
"""
import csv
import json
import os
import re
import time

from rag_core import build_retriever

# ---- Must match the names in retrieval_questions.json ----
DOCUMENTS = ["KNN.pdf", "ML Self Notes (AutoRecovered).docx"]
# -----------------------------------------------------------

QUESTIONS_FILE = "retrieval_questions.json"
RESULTS_FILE = "retrieval_results.csv"
MODES = ["semantic", "keyword", "hybrid", "rerank"]


def find_file(name):
    """The file is looked for in the "documents" folder first, then in this folder."""
    for folder in ("documents", "."):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def clean(text):
    """Lower case, one space between words, every dash type becomes '-'."""
    text = text.lower()
    for dash in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"]:
        text = text.replace(dash, "-")
    return re.sub(r"\s+", " ", text)


def first_hit_rank(chunks, gold_phrases):
    """1-based position of the first chunk that holds a gold phrase, or None."""
    gold = [clean(g) for g in gold_phrases]
    for rank, chunk in enumerate(chunks, start=1):
        text = clean(chunk.page_content)
        if any(g in text for g in gold):
            return rank
    return None


def main():
    for name in DOCUMENTS:
        if find_file(name) is None:
            raise SystemExit(f"File not found: {name}. Put it in the documents folder or change DOCUMENTS.")

    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = json.load(f)
    for q in questions:
        if q["document"] not in DOCUMENTS:
            raise SystemExit(f'Question {q["id"]} uses "{q["document"]}", which is not in DOCUMENTS.')

    print("Building indexes (one time)...")
    retrievers = {name: build_retriever(find_file(name), name)[0] for name in DOCUMENTS}

    modes = list(MODES)
    ranks = {m: {} for m in modes}       # ranks[mode][question id] = rank or None
    seconds = {m: [] for m in modes}

    for mode in list(modes):
        print(f"\nMode: {mode}")
        try:
            # warm-up call, so loading a model is not counted in the timing
            retrievers[DOCUMENTS[0]].retrieve("warm up", mode=mode)
        except Exception as error:
            print(f"  skipped ({str(error)[:100]})")
            modes.remove(mode)
            continue
        for q in questions:
            start = time.perf_counter()
            chunks = retrievers[q["document"]].retrieve(q["question"], mode=mode)
            seconds[mode].append(time.perf_counter() - start)
            ranks[mode][q["id"]] = first_hit_rank(chunks, q["gold"])

    # ---- Table ----
    n = len(questions)
    print("\n" + "=" * 66)
    print(f"{n} questions, 2 documents")
    print(f"{'Mode':10} {'Hit@1':>7} {'Hit@3':>7} {'Hit@6':>7} {'MRR':>7} {'ms/query':>10}")
    for mode in modes:
        r = ranks[mode]
        hit1 = sum(1 for v in r.values() if v == 1) / n
        hit3 = sum(1 for v in r.values() if v is not None and v <= 3) / n
        hit6 = sum(1 for v in r.values() if v is not None) / n
        mrr = sum(1 / v for v in r.values() if v) / n
        ms = 1000 * sum(seconds[mode]) / len(seconds[mode])
        print(f"{mode:10} {hit1:>7.2f} {hit3:>7.2f} {hit6:>7.2f} {mrr:>7.2f} {ms:>10.0f}")

    print("\nQuestions each mode MISSED (right chunk not in the results):")
    for mode in modes:
        missed = [q["id"] for q in questions if ranks[mode][q["id"]] is None]
        print(f"  {mode:10} {missed if missed else 'none'}")

    # ---- Save per-question ranks ----
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question"] + [f"{m}_rank" for m in modes])
        for q in questions:
            writer.writerow([q["id"], q["question"]] + [ranks[m][q["id"]] or "miss" for m in modes])
    print(f"\nRank of the right chunk for every question is in {RESULTS_FILE} ('miss' = not found).")
    print("Note: 'semantic' returns at most 4 chunks, so its Hit@6 cannot be higher than Hit@4.")
    print("Small test: 13 questions. Use the numbers to compare modes, not as a general score.")


if __name__ == "__main__":
    main()
