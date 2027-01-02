"""
Stage 14 of the plan - a multi-agent team (Team mode).

Several agents, each with its own job and its own tools, work together:

    supervisor  -->  documents agent   (the Graph pipeline: plan, search, answer, judge)   -->  writer
                \\->  website agent     (the browser agent: reads one website you choose)  -/

  supervisor        a small model reads the question and decides who is needed: your documents,
                    the website, or both. With no website address it needs no model call at all.
  documents agent   answers from your uploaded files (graph_agent.py)
  website agent     opens the website you gave and reads it (browser_agent.py)
  writer            when both agents worked, the main model merges the two reports into one answer
                    and keeps "From your documents" and "From the website" apart.
                    When only one agent worked, its answer is used as it is.

The two agents run at the same time. The website agent runs as its own program (a subprocess), which
keeps the browser away from the app and keeps the app alive if the browser crashes.

Failure handling: if one agent fails, the other agent's answer is still shown, with a note.
A Groq daily limit is passed on to the app.

Usage:  answer, steps, stats = run_team(client, documents, question, website_url=None, history=None)
"""
import json
import operator
import os
import subprocess
import sys
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agent import MODEL as MODEL_MAIN, call_model, write_log
from graph_agent import MODEL_PLAN, ask_model, parse_json, run_graph_agent

HERE = os.path.dirname(os.path.abspath(__file__))
WEBSITE_TIMEOUT = 150          # seconds before the website agent is stopped


class State(TypedDict):
    question: str
    history: list
    website_url: str
    route: str                 # documents / website / both
    website_goal: str
    results: Annotated[list, operator.add]     # each agent adds its report here
    answer: str


def is_daily_limit(error):
    text = str(error)
    return ("429" in text or "rate limit" in text.lower()) and "per day" in text


def build_team(client, documents, run, steps):
    def record(tool, arguments, chars, seconds):
        steps.append({"tool": tool, "arguments": arguments, "result_chars": chars, "seconds": round(seconds, 2)})
        write_log({"question": run["question"], "type": "tool", "tool": tool, "arguments": arguments,
                   "result_chars": chars, "seconds": round(seconds, 2)})

    # ---- supervisor ----
    def supervisor(state):
        start = time.perf_counter()
        route, goal, note = "documents", state["question"], ""
        if state["website_url"]:
            system = (
                "You are a supervisor. Decide who should work on the question.\n"
                f"Documents available: {', '.join(documents) or 'none'}.\n"
                f"Website available: {state['website_url']}\n"
                'Reply with JSON only: {"route": "documents" or "website" or "both", "website_goal": "..."}\n'
                "- documents: the answer is in the uploaded documents.\n"
                "- website: the answer is on the website.\n"
                '- both: the question needs the documents AND the website (for example "compare").\n'
                '"website_goal" = what to find on the website, as a short stand-alone instruction.'
            )
            try:
                raw = ask_model(client, run, "supervisor", MODEL_PLAN,
                                [{"role": "system", "content": system}, {"role": "user", "content": state["question"]}])
                data = parse_json(raw) or {}
                if data.get("route") in ("documents", "website", "both"):
                    route = data["route"]
                    goal = str(data.get("website_goal") or state["question"]).strip()
                else:
                    route, note = "both", " (fallback: both)"
            except Exception as error:
                if is_daily_limit(error):
                    raise
                route, note = "both", " (fallback: both)"
        record("supervisor", f"route: {route}{note}", len(route), time.perf_counter() - start)
        return {"route": route, "website_goal": goal}

    def after_supervisor(state):
        sends = []
        if state["route"] in ("documents", "both"):
            sends.append(Send("documents_agent", {"question": state["question"], "history": state["history"]}))
        if state["route"] in ("website", "both"):
            sends.append(Send("website_agent", {"goal": state["website_goal"], "url": state["website_url"]}))
        return sends

    # ---- documents agent ----
    def documents_agent(payload):
        try:
            answer, worker_steps, stats = run_graph_agent(
                client, documents, payload["question"], history=payload["history"], log_summary=False)
            return {"results": [{"worker": "documents", "answer": answer, "steps": worker_steps, "stats": stats}]}
        except Exception as error:
            if is_daily_limit(error):
                raise
            return {"results": [{"worker": "documents", "error": str(error)[:150], "steps": [], "stats": {}}]}

    # ---- website agent (its own program) ----
    def website_agent(payload):
        start = time.perf_counter()
        try:
            done = subprocess.run(
                [sys.executable, os.path.join(HERE, "browser_agent.py"), payload["goal"], payload["url"], "--json"],
                capture_output=True, text=True, encoding="utf-8", timeout=WEBSITE_TIMEOUT, cwd=HERE,
                env={**os.environ, "GROQ_API_KEY": client.api_key})
            lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
            if not lines:
                reason = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
                raise RuntimeError(reason[0][:150])
            data = json.loads(lines[-1])
            return {"results": [{"worker": "website", "answer": data["answer"], "steps": data["steps"],
                                 "stats": data["stats"], "url": payload["url"]}]}
        except subprocess.TimeoutExpired:
            return {"results": [{"worker": "website", "error": f"took longer than {WEBSITE_TIMEOUT} s", "steps": [], "stats": {}}]}
        except Exception as error:
            return {"results": [{"worker": "website", "error": str(error)[:150], "steps": [], "stats": {}}]}

    # ---- writer ----
    def writer(state):
        start = time.perf_counter()
        good = [r for r in state["results"] if r.get("answer")]
        failed = [r for r in state["results"] if not r.get("answer")]
        notes = "".join(f"\n\n\u26a0\ufe0f The {r['worker']} agent failed: {r.get('error', 'unknown error')}" for r in failed)

        if not good:
            answer = "No agent could answer." + notes
        elif len(good) == 1:
            if state["website_url"]:
                label = "From your documents" if good[0]["worker"] == "documents" else f"From the website ({state['website_url']})"
                answer = f"**{label}:**\n\n{good[0]['answer']}{notes}"
            else:
                answer = good[0]["answer"] + notes
        else:
            reports = "\n\n".join(
                f"REPORT FROM {'YOUR DOCUMENTS' if r['worker'] == 'documents' else 'THE WEBSITE'}:\n{r['answer']}" for r in good)
            system = (
                "Combine two reports into one answer to the question. Rules: use only facts that are in the reports; "
                'keep the two sources apart with the headings "From your documents" and "From the website"; '
                "keep any page citations and the website address; if the reports disagree or one found nothing, say so; "
                "finish with a one-line comparison or conclusion only if the question asks for one."
            )
            text = ask_model(client, run, "writer", MODEL_MAIN,
                             [{"role": "system", "content": system},
                              {"role": "user", "content": f"Question: {state['question']}\n\n{reports}"}])
            answer = text.strip() + notes
        record("writer", f"{len(good)} report(s) used", len(answer), time.perf_counter() - start)
        return {"answer": answer}

    graph = StateGraph(State)
    graph.add_node("supervisor", supervisor)
    graph.add_node("documents_agent", documents_agent)
    graph.add_node("website_agent", website_agent)
    graph.add_node("writer", writer)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", after_supervisor, ["documents_agent", "website_agent"])
    graph.add_edge("documents_agent", "writer")
    graph.add_edge("website_agent", "writer")
    graph.add_edge("writer", END)
    return graph.compile()


def run_team(client, documents, question, website_url=None, history=None):
    """Returns (answer, steps, stats), the same shape as the other modes."""
    run = {"question": question, "mode": "team", "model_calls": 0, "tool_calls": 0, "seconds": 0.0,
           "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    steps = []
    started = time.perf_counter()

    state = build_team(client, documents, run, steps).invoke({
        "question": question, "history": list(history or []), "website_url": (website_url or "").strip(),
        "route": "", "website_goal": "", "results": [], "answer": ""})

    # order: supervisor, then each agent's steps (named after the agent), then the writer
    own = list(steps)
    steps.clear()
    steps.extend(own[:1])
    for result in state["results"]:
        for step in result.get("steps", []):
            steps.append({**step, "tool": f"{result['worker']}/{step['tool']}"})
    steps.extend(own[1:])
    for result in state["results"]:
        for key in ("model_calls", "prompt_tokens", "completion_tokens", "total_tokens"):
            run[key] += result.get("stats", {}).get(key, 0)

    run["seconds"] = round(time.perf_counter() - started, 2)
    run["tool_calls"] = len(steps)
    write_log({"type": "summary", **run})
    return state["answer"], steps, run
