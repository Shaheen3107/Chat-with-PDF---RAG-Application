"""
Graph-mode evaluation: the same 17 questions and the same checker as evaluate.py.

Run:   python evaluate_graph.py
Needs: GROQ_API_KEY set in the same terminal, plus evaluate.py,
       eval_questions.json and the two documents.

Results are saved after every question in graph_eval_results.csv. If Groq's daily
limit stops the run, run the same command again later to continue.
"""
from csv import DictReader, DictWriter
from json import load
from os import environ
from os.path import exists
from time import sleep, time

from groq import Groq

from evaluate import DOCUMENTS, QUESTIONS_FILE, find_file, is_correct, run_with_retry
from graph_agent import run_graph_agent
from rag_core import build_retriever

RESULTS_FILE = "graph_eval_results.csv"
FIELDS = ["id", "correct", "seconds", "tokens", "model_calls", "verdict", "rewritten", "question", "answer"]
PAUSE_SECONDS = 20  # helps stay under Groq's tokens-per-minute limit


def check(question, answer):
    """evaluate.py's checker, ignoring the warning line that Graph mode adds."""
    return is_correct(question, answer.split("\n\n\u26a0")[0].split("\n\n\u2139")[0])


def load_rows(question_by_id):
    rows = {}
    if exists(RESULTS_FILE):
        with open(RESULTS_FILE, encoding="utf-8") as f:
            for row in DictReader(f):
                number = int(row["id"])
                if number not in question_by_id:
                    continue
                row.update(id=number,
                           correct=check(question_by_id[number], row["answer"]),
                           seconds=float(row["seconds"]),
                           tokens=int(row["tokens"]),
                           model_calls=int(row["model_calls"]),
                           rewritten=row["rewritten"] == "True")
                rows[number] = row
    return rows


def save_rows(rows):
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))


def print_group(title, rows, ids):
    chosen = [rows[i] for i in ids if i in rows]
    print(f"\n{title} ({len(chosen)} of {len(ids)} answered)")
    if chosen:
        count = len(chosen)
        print(f"  Correct:         {sum(r['correct'] for r in chosen)}/{count}")
        print(f"  Average seconds: {sum(r['seconds'] for r in chosen) / count:.1f}")
        print(f"  Average tokens:  {sum(r['tokens'] for r in chosen) / count:,.0f}")


def report(rows, questions):
    single = [q["id"] for q in questions if q["document"] in DOCUMENTS]
    others = [q["id"] for q in questions if q["document"] not in DOCUMENTS]
    print_group("Single-document questions", rows, single)
    print_group("Cross-document and not-in-documents questions", rows, others)
    answered = rows.values()
    print(f"\nModel requests:       {sum(r['model_calls'] for r in answered)}")
    print(f"Answers rewritten:    {sum(r['rewritten'] for r in answered)}")
    print(f"Flagged unsupported:  {sum(r['verdict'] == 'unsupported' for r in answered)}")
    print(f"Not checked by judge: {sum(r['verdict'] == 'unchecked' for r in answered)}")
    print(f"FAIL (read these in {RESULTS_FILE}): {[i for i in sorted(rows) if not rows[i]['correct']] or 'none'}")


def main():
    api_key = environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit('GROQ_API_KEY is not set. In PowerShell run: $env:GROQ_API_KEY="your key"')
    for name in DOCUMENTS:
        if find_file(name) is None:
            raise SystemExit(f"File not found: {name}. Put it in the documents folder.")

    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = load(f)
    rows = load_rows({q["id"]: q for q in questions})
    print(f"Answers already saved: {len(rows)}")

    print("Building indexes (one time)...")
    documents = {name: {"retriever": build_retriever(find_file(name), name)[0]} for name in DOCUMENTS}
    client = Groq(api_key=api_key)

    for q in questions:
        if q["id"] in rows:
            continue
        print(f"\nQ{q['id']}: {q['question']}")
        start = time()
        result, error = run_with_retry(lambda: run_graph_agent(client, documents, q["question"]))
        seconds = round(time() - start, 2)
        if error:
            if "per day" in error:
                print("\nGroq's daily limit is used up. Run the script again after it resets.")
                break
            print(f"  error, not saved ({error[:80]})")
        else:
            answer, steps, stats = result
            ok = check(q, answer)
            rows[q["id"]] = {"id": q["id"], "correct": ok, "seconds": seconds,
                             "tokens": stats["total_tokens"], "model_calls": stats["model_calls"],
                             "verdict": stats["verdict"],
                             "rewritten": sum(step["tool"] == "answer" for step in steps) > 1,
                             "question": q["question"], "answer": answer}
            save_rows(rows)
            print(f"  {'PASS' if ok else 'FAIL'}  {seconds} s  {stats['total_tokens']} tokens")
        sleep(PAUSE_SECONDS)

    report(rows, questions)


if __name__ == "__main__":
    main()
