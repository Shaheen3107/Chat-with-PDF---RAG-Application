"""
Stage 5 - evaluation.
Runs every question in eval_questions.json in Normal mode and Agent mode,
then prints accuracy, average seconds and average tokens.

How the answers are checked (simple on purpose):
  - Normal question: the answer must contain every word in "answer_contains"
    (capital letters and different dash types do not matter).
  - Question whose answer is NOT in the documents ("document": "none"):
    the answer must say "I don't know".
  - Normal mode searches one document, so questions about "both" documents
    are only run in Agent mode.

Resume: results are saved after every answer in eval_results.csv. If Groq's
daily limit stops the run, just run the script again later - it skips the
questions that already have an answer and runs only the missing ones.
An answer that is an error is never saved and never counted.

Run:   python evaluate.py
Needs: GROQ_API_KEY set in the same terminal, and the two document files
       in this folder (names are in DOCUMENTS below).
"""
import csv
import json
import os
import time

from groq import Groq

from agent import run_agent
from rag_core import ask, build_answer_chain, build_retriever

# ---- Change these two names if your files are called something else ----
DOCUMENTS = ["KNN.pdf", "ML Self Notes (AutoRecovered).docx"]
# ------------------------------------------------------------------------

QUESTIONS_FILE = "eval_questions.json"
RESULTS_FILE = "eval_results.csv"
FIELDS = ["id", "mode", "correct", "seconds", "tokens", "question", "answer"]
PAUSE_SECONDS = 3  # small wait between questions so Groq's limit is not hit


def find_file(name):
    """The file is looked for in the "documents" folder first, then in this folder."""
    for folder in ("documents", "."):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def clean(text):
    """Lower case, and turn every kind of dash into a normal '-'."""
    text = text.lower()
    for dash in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"]:
        text = text.replace(dash, "-")
    return text


def is_correct(question, answer):
    text = clean(answer)
    if question["document"] == "none":
        return "don't know" in text or "do not know" in text or "don\u2019t know" in text
    return all(clean(word) in text for word in question["answer_contains"])


def run_with_retry(function, tries=3):
    """Run function(). Returns (result, None) or (None, error_text)."""
    error_text = ""
    for attempt in range(tries):
        try:
            return function(), None
        except Exception as error:
            error_text = str(error)
            if "per day" in error_text:      # daily limit: waiting a minute will not help
                return None, error_text
            if attempt < tries - 1:
                time.sleep(20 * (attempt + 1))
    return None, error_text


def load_saved_rows(question_by_id):
    """Read earlier results; drop error rows; re-check the rest with the current checker."""
    rows = {}
    if not os.path.exists(RESULTS_FILE):
        return rows
    with open(RESULTS_FILE, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["answer"].startswith("ERROR"):
                continue
            q = question_by_id.get(int(row["id"]))
            if q is None:
                continue
            row["id"] = int(row["id"])
            row["seconds"] = float(row["seconds"])
            row["tokens"] = int(row["tokens"]) if row["tokens"] != "" else ""
            row["correct"] = is_correct(q, row["answer"])
            rows[(row["id"], row["mode"])] = row
    return rows


def save_rows(rows):
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])


def print_summary(rows, questions):
    def pick(mode, ids):
        return [r for (i, m), r in rows.items() if m == mode and i in ids]

    def line(mode, chosen):
        n = len(chosen)
        if n == 0:
            return f"{mode:8} {'no answers yet':>40}"
        correct = sum(r["correct"] for r in chosen)
        avg_sec = round(sum(r["seconds"] for r in chosen) / n, 1)
        tokens = [r["tokens"] for r in chosen if r["tokens"] != ""]
        avg_tok = round(sum(tokens) / len(tokens)) if tokens else "-"
        return f"{mode:8} {n:>9} {correct:>8} {str(round(100 * correct / n)) + '%':>9} {avg_sec:>8} {str(avg_tok):>11}"

    ids = {q["id"] for q in questions}
    both_ids = {i for i in ids if (i, "Normal") in rows and (i, "Agent") in rows}

    print("\n" + "=" * 62)
    print(f"Questions answered in BOTH modes: {len(both_ids)}")
    print(f"{'Mode':8} {'Questions':>9} {'Correct':>8} {'Accuracy':>9} {'Avg sec':>8} {'Avg tokens':>11}")
    print(line("Normal", pick("Normal", both_ids)))
    print(line("Agent", pick("Agent", both_ids)))

    agent_only = {q["id"] for q in questions if q["document"] in ("both", "none")}
    print(f"\nAgent on comparison and not-in-documents questions ({len(agent_only)} in the file):")
    print(line("Agent", pick("Agent", agent_only)))

    total = sum(1 for q in questions for _ in (["Normal", "Agent"] if q["document"] in
                [d for d in DOCUMENTS] else ["Agent"]))
    missing = total - len(rows)
    if missing > 0:
        print(f"\n{missing} answers are still missing. Run the script again later to fill them in.")
    print(f"\nAll answers are in {RESULTS_FILE}. Read the FAIL rows before trusting the numbers:")
    print("a FAIL can mean a wrong answer OR a correct answer worded differently.")
    print("Normal mode tokens are not counted, so its token column is empty.")


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit('GROQ_API_KEY is not set. In PowerShell run: $env:GROQ_API_KEY="your key"')

    for name in DOCUMENTS:
        if find_file(name) is None:
            raise SystemExit(f"File not found: {name}. Put it in the documents folder or change DOCUMENTS.")

    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = json.load(f)

    known = set(DOCUMENTS) | {"both", "none"}
    for q in questions:
        if q["document"] not in known:
            raise SystemExit(
                f'Question {q["id"]} uses the document name "{q["document"]}", which is not in DOCUMENTS. '
                "Make the names in eval_questions.json and DOCUMENTS exactly the same."
            )

    rows = load_saved_rows({q["id"]: q for q in questions})
    print(f"Answers already saved: {len(rows)}")

    print("Building indexes (one time)...")
    documents = {}
    for name in DOCUMENTS:
        retriever, n_pages, n_chunks = build_retriever(find_file(name), name)
        documents[name] = {"retriever": retriever, "n_pages": n_pages, "n_chunks": n_chunks}
        print(f"  {name}: {n_pages} pages, {n_chunks} chunks")

    chain = build_answer_chain(api_key)
    client = Groq(api_key=api_key)

    def stop_for_daily_limit():
        save_rows(rows)
        print("\nGroq's daily request limit is used up. Your answers so far are saved.")
        print("Wait for the limit to reset (the error message says how long), then run the script again.")
        print_summary(rows, questions)
        raise SystemExit(0)

    for q in questions:
        todo_normal = q["document"] in documents and (q["id"], "Normal") not in rows
        todo_agent = (q["id"], "Agent") not in rows
        if not (todo_normal or todo_agent):
            continue
        print(f"\nQ{q['id']}: {q['question']}")

        if todo_normal:
            start = time.time()
            result, error = run_with_retry(
                lambda: ask(documents[q["document"]]["retriever"], chain, q["question"], mode="hybrid")
            )
            seconds = round(time.time() - start, 2)
            if error:
                if "per day" in error:
                    stop_for_daily_limit()
                print(f"  Normal: error, not saved ({error[:80]})")
            else:
                answer = result[0]
                ok = is_correct(q, answer)
                rows[(q["id"], "Normal")] = {"id": q["id"], "mode": "Normal", "correct": ok, "seconds": seconds,
                                             "tokens": "", "question": q["question"], "answer": answer}
                save_rows(rows)
                print(f"  Normal: {'PASS' if ok else 'FAIL'}  {seconds} s")
            time.sleep(PAUSE_SECONDS)

        if todo_agent:
            start = time.time()
            result, error = run_with_retry(lambda: run_agent(client, documents, q["question"]))
            seconds = round(time.time() - start, 2)
            if error:
                if "per day" in error:
                    stop_for_daily_limit()
                print(f"  Agent:  error, not saved ({error[:80]})")
            else:
                answer = result[0]
                stats = result[2] if len(result) > 2 and result[2] else {}
                if answer.startswith("ERROR") or "rate limit" in answer.lower() and "error" in answer.lower():
                    if "per day" in answer:
                        stop_for_daily_limit()
                    print("  Agent:  error inside the answer, not saved")
                else:
                    ok = is_correct(q, answer)
                    rows[(q["id"], "Agent")] = {"id": q["id"], "mode": "Agent", "correct": ok, "seconds": seconds,
                                                "tokens": stats.get("total_tokens", ""),
                                                "question": q["question"], "answer": answer}
                    save_rows(rows)
                    print(f"  Agent:  {'PASS' if ok else 'FAIL'}  {seconds} s  {stats.get('total_tokens', '?')} tokens")
            time.sleep(PAUSE_SECONDS)

    save_rows(rows)
    print_summary(rows, questions)


if __name__ == "__main__":
    main()
