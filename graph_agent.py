"""
Stage 12 - a LangGraph pipeline (Graph mode).

The agent in agent.py lets the model decide every step. This pipeline is a fixed graph instead:

    plan  ->  research (one search per sub-question, IN PARALLEL)  ->  answer  ->  judge
                                                                          ^          |
                                                                          +-- retry -+   (if the judge finds unsupported claims)

  plan      a small model splits the question into up to 3 sub-questions (or replies to small talk)
  research  searches the documents for each sub-question at the same time. No model call, so it is free
  answer    the main model writes the answer from the evidence only, with page citations
  judge     a second model checks every claim against the evidence. If a claim is unsupported the
            answer is rewritten once; if it is still unsupported the answer is shown with a warning

Failure handling: a failed plan falls back to searching the original question; a failed judge marks the
answer "unchecked"; a per-minute Groq limit is waited out once; a daily limit is passed on to the app.

Usage is the same as run_agent:  answer, steps, stats = run_graph_agent(client, documents, question)
"""
import json
import operator
import re
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agent import MODEL as MODEL_MAIN, call_model, write_log

# Groq's free limits belong to each MODEL, so the work is spread over two models.
MODEL_PLAN = "openai/gpt-oss-20b"
MODEL_JUDGE = "openai/gpt-oss-20b"

MAX_SUB_QUESTIONS = 3
MAX_EVIDENCE_CHARS = 12000     # keeps each call under Groq's tokens-per-minute limit
MAX_ANSWER_TRIES = 2           # the first answer + one rewrite
NO_ANSWER = "I don't know based on the provided documents."


class State(TypedDict):
    question: str
    history_text: str
    sub_questions: list
    direct_reply: str
    evidence: Annotated[list, operator.add]   # every parallel search adds its result here
    evidence_text: str
    answer: str
    verdict: str          # supported / unsupported / unchecked / skipped
    issues: str
    attempts: int


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def parse_json(text):
    """The first {...} block in the text as a dict, or None."""
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, TypeError):
        return None


def ask_model(client, run, label, model, messages):
    """One model call. A short per-minute limit is waited out once; anything else is raised."""
    for attempt in range(2):
        try:
            response = call_model(client, run, label, model=model, messages=messages)
            return response.choices[0].message.content or ""
        except Exception as error:
            text = str(error)
            limited = "429" in text or "rate limit" in text.lower()
            wait = re.search(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s", text)
            seconds = (60 * int(wait.group(1) or 0) + float(wait.group(2))) if wait else 10
            if attempt == 1 or not limited or "per day" in text or seconds > 25:
                raise
            time.sleep(seconds + 1)


def assemble_evidence(items):
    """Join the found passages into one text. Takes the best passage of every search first, so
    when the text is cut at the size limit no sub-question is left out. Duplicates are dropped."""
    lists = [item["texts"] for item in items]
    seen, parts, total = set(), [], 0
    for rank in range(max((len(t) for t in lists), default=0)):
        for texts in lists:
            if rank < len(texts) and texts[rank] not in seen:
                seen.add(texts[rank])
                if total + len(texts[rank]) > MAX_EVIDENCE_CHARS and parts:
                    return "\n\n".join(parts)
                parts.append(texts[rank])
                total += len(texts[rank])
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# The graph
# --------------------------------------------------------------------------
def build_graph(client, documents, run, steps):
    names = list(documents)

    def record(tool, arguments, chars, seconds):
        steps.append({"tool": tool, "arguments": arguments, "result_chars": chars, "seconds": round(seconds, 2)})
        write_log({"question": run["question"], "type": "tool", "tool": tool,
                   "arguments": arguments, "result_chars": chars, "seconds": round(seconds, 2)})

    # ---- plan ----
    def plan(state):
        start = time.perf_counter()
        system = (
            "You plan how to answer a question about uploaded documents.\n"
            f"Documents: {', '.join(names)}.\n"
            'Reply with JSON only, in this form: {"needs_documents": true, "reply": "", '
            '"sub_questions": [{"question": "...", "document": "<file name or all>"}]}\n'
            "Rules:\n"
            '- ONLY greetings, thanks, or questions about what you can do: "needs_documents": false, and put a '
            'short friendly reply in "reply". The reply must never contain facts.\n'
            "- EVERY other question needs the documents, even general knowledge such as capitals, dates or "
            "definitions: you may only answer from the documents, so give sub_questions for it.\n"
            "- Otherwise give 1 to 3 sub_questions. Each must be a stand-alone search query made of topic "
            "keywords, never people's names.\n"
            "- To compare documents, give one sub_question per document.\n"
            '- If you are not sure which document to search, use "all".\n'
            "- If the question refers to earlier chat (he, it, that), rewrite it in full."
        )
        user = (f"Earlier chat:\n{state['history_text']}\n\n" if state["history_text"] else "") + \
               f"Question: {state['question']}"
        plan_data = None
        try:
            raw = ask_model(client, run, "plan", MODEL_PLAN,
                            [{"role": "system", "content": system}, {"role": "user", "content": user}])
            plan_data = parse_json(raw)
        except Exception as error:
            if "per day" in str(error):
                raise                          # a daily limit cannot be fixed by a fallback

        if plan_data and plan_data.get("needs_documents") is False and str(plan_data.get("reply", "")).strip():
            record("plan", "small talk", len(plan_data["reply"]), time.perf_counter() - start)
            return {"direct_reply": plan_data["reply"].strip(), "sub_questions": []}

        subs = []
        for item in (plan_data or {}).get("sub_questions", []) if isinstance(plan_data, dict) else []:
            if isinstance(item, dict) and str(item.get("question", "")).strip():
                document = item.get("document") if item.get("document") in documents else "all"
                subs.append({"question": str(item["question"]).strip(), "document": document})
        subs = subs[:MAX_SUB_QUESTIONS]
        note = ""
        if not subs:                           # failed plan: search the original question everywhere
            subs = [{"question": state["question"], "document": "all"}]
            note = " (fallback plan)"
        record("plan", "; ".join(f"{s['question']} [{s['document']}]" for s in subs) + note,
               len(json.dumps(subs)), time.perf_counter() - start)
        return {"sub_questions": subs, "direct_reply": ""}

    def after_plan(state):
        if state["direct_reply"]:
            return END
        return [Send("research", {"sub_question": s["question"], "document": s["document"]})
                for s in state["sub_questions"]]

    # ---- research (runs once per sub-question, all at the same time) ----
    def research(payload):
        start = time.perf_counter()
        targets = names if payload["document"] == "all" else [payload["document"]]
        per_document = 4 if len(targets) == 1 else 3
        texts = []
        try:
            for name in targets:
                found = documents[name]["retriever"].retrieve(payload["sub_question"], mode="hybrid")
                texts += [chunk.page_content for chunk in found[:per_document]]
        except Exception as error:             # one failed search must not stop the others
            record("research", f"{payload['sub_question']} -> ERROR {str(error)[:80]}", 0, time.perf_counter() - start)
            return {"evidence": []}
        record("research", f"{payload['sub_question']} [{payload['document']}]",
               sum(len(t) for t in texts), time.perf_counter() - start)
        return {"evidence": [{"sub_question": payload["sub_question"], "texts": texts}]}

    # ---- answer ----
    def answer(state):
        start = time.perf_counter()
        evidence_text = state["evidence_text"] or assemble_evidence(state["evidence"])
        if not evidence_text.strip():
            record("answer", "no evidence found", 0, time.perf_counter() - start)
            return {"answer": NO_ANSWER, "evidence_text": "", "attempts": state["attempts"] + 1}
        system = (
            "Answer the question using ONLY the evidence below. Each passage starts with a header "
            "[Document: ... | page: N]. After each fact cite it like (KNN.pdf p.2), using the file name "
            f'and page. If the evidence does not contain the answer, say "{NO_ANSWER}" '
            "Write formulas in plain text, not LaTeX."
        )
        user = f"Question: {state['question']}\n\nEvidence:\n{evidence_text}"
        if state["verdict"] == "unsupported" and state["issues"]:
            user += (f"\n\nA reviewer found this problem in your previous answer: {state['issues']}\n"
                     f"Previous answer:\n{state['answer']}\nWrite a corrected answer. Remove or fix the unsupported claim.")
        text = ask_model(client, run, "answer", MODEL_MAIN,
                         [{"role": "system", "content": system}, {"role": "user", "content": user}])
        record("answer", f"try {state['attempts'] + 1}", len(text), time.perf_counter() - start)
        return {"answer": text.strip(), "evidence_text": evidence_text, "attempts": state["attempts"] + 1}

    # ---- judge ----
    def judge(state):
        start = time.perf_counter()
        if state["answer"].startswith("I don't know") or not state["evidence_text"]:
            record("judge", "skipped (nothing to check)", 0, time.perf_counter() - start)
            return {"verdict": "skipped", "issues": ""}
        system = (
            "You check an answer against evidence. Reply with JSON only: "
            '{"verdict": "supported" or "unsupported", "issues": "one short sentence"}.\n'
            '"supported" = every factual claim in the answer is backed by the evidence '
            "(different wording is fine). "
            '"unsupported" = at least one claim is missing from, or contradicts, the evidence; name it in "issues".'
        )
        user = (f"Question: {state['question']}\n\nEvidence:\n{state['evidence_text']}\n\n"
                f"Answer to check:\n{state['answer']}")
        try:
            raw = ask_model(client, run, "judge", MODEL_JUDGE,
                            [{"role": "system", "content": system}, {"role": "user", "content": user}])
            data = parse_json(raw) or {}
            verdict = data.get("verdict") if data.get("verdict") in ("supported", "unsupported") else "unchecked"
            issues = str(data.get("issues", ""))[:300]
        except Exception as error:
            if "per day" in str(error):
                raise
            verdict, issues = "unchecked", f"judge failed: {str(error)[:80]}"
        record("judge", f"{verdict}" + (f": {issues}" if issues else ""), len(issues), time.perf_counter() - start)
        return {"verdict": verdict, "issues": issues}

    def after_judge(state):
        if state["verdict"] == "unsupported" and state["attempts"] < MAX_ANSWER_TRIES:
            return "answer"
        return END

    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("research", research)
    graph.add_node("answer", answer)
    graph.add_node("judge", judge)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_plan, ["research", END])
    graph.add_edge("research", "answer")
    graph.add_edge("answer", "judge")
    graph.add_conditional_edges("judge", after_judge, ["answer", END])
    return graph.compile()


# --------------------------------------------------------------------------
# Same shape as run_agent: returns (answer, steps, stats)
# --------------------------------------------------------------------------
def run_graph_agent(client, documents, question, history=None, log_summary=True):
    history_text = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in (history or [])[-4:])
    steps = []
    run = {"question": question, "mode": "graph", "model_calls": 0, "tool_calls": 0, "seconds": 0.0,
           "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    started = time.perf_counter()

    graph = build_graph(client, documents, run, steps)
    state = graph.invoke({
        "question": question, "history_text": history_text, "sub_questions": [], "direct_reply": "",
        "evidence": [], "evidence_text": "", "answer": "", "verdict": "", "issues": "", "attempts": 0,
    })

    answer = state["direct_reply"] or state["answer"]
    if state["verdict"] == "unsupported":
        answer += f"\n\n\u26a0\ufe0f Not fully verified: {state['issues']}"
    elif state["verdict"] == "unchecked":
        answer += "\n\n\u2139\ufe0f The checking step failed, so this answer was not verified."

    run["seconds"] = round(time.perf_counter() - started, 2)
    run["tool_calls"] = len(steps)
    run["verdict"] = state["verdict"] or "none"
    if log_summary:
        write_log({"type": "summary", **run})
    return answer, steps, run
