"""
Stage 9 - Monitoring page.

Put this file in a folder called "pages" next to app.py.
Streamlit then adds a "Monitoring" page to the sidebar automatically.
It reads agent_log.jsonl (written by agent.py) and shows time and token numbers.
Only Agent mode is logged; Normal mode is not.
"""
import json
import os

import pandas as pd
import streamlit as st

try:
    from agent import LOG_FILE
except ImportError:
    LOG_FILE = "agent_log.jsonl"

st.set_page_config(page_title="Monitoring", page_icon="📊", layout="wide")
st.title("📊 Agent monitoring")

# Question text is shown only on your own computer (where chats are saved).
# On a public host the log holds visitors' questions, so those stay hidden.
SHOW_QUESTIONS = os.path.isdir("chat_history")


@st.cache_data(show_spinner=False)
def read_log(path, modified):
    """All lines of the log as a list of dicts. Bad lines are skipped."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


if not os.path.exists(LOG_FILE):
    st.info("No log yet. Ask the agent a question in Agent mode, then come back here.")
    st.stop()

records = read_log(LOG_FILE, os.path.getmtime(LOG_FILE))
summaries = pd.DataFrame([r for r in records if r.get("type") == "summary"])
tools = pd.DataFrame([r for r in records if r.get("type") == "tool"])

if summaries.empty:
    st.info("The log has no finished questions yet.")
    st.stop()

summaries["time"] = pd.to_datetime(summaries["time"])
summaries = summaries.sort_values("time").reset_index(drop=True)
summaries["question_no"] = summaries.index + 1   # 1, 2, 3 ... in the order they were asked

# ---- Numbers ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Questions answered", len(summaries))
c2.metric("Average seconds", round(summaries["seconds"].mean(), 1))
c3.metric("Average tokens", int(summaries["total_tokens"].mean()))
c4.metric("Total tokens used", int(summaries["total_tokens"].sum()))

c5, c6, c7, c8 = st.columns(4)
c5.metric("Average model calls", round(summaries["model_calls"].mean(), 1))
c6.metric("Average tool calls", round(summaries["tool_calls"].mean(), 1))
c7.metric("Slowest answer (s)", round(summaries["seconds"].max(), 1))
c8.metric("Answers with no tool", int((summaries["tool_calls"] == 0).sum()))

st.caption(f"{summaries['time'].min():%d %b %Y} to {summaries['time'].max():%d %b %Y} · "
           "Only Agent mode is logged.")

# ---- Charts ----
left, right = st.columns(2)
with left:
    st.subheader("Seconds per question (in the order asked)")
    st.line_chart(summaries.set_index("question_no")["seconds"])
with right:
    st.subheader("Tokens per question (in the order asked)")
    st.bar_chart(summaries.set_index("question_no")["total_tokens"])

st.subheader("Which tools the agent used")
if tools.empty:
    st.write("No tool calls yet.")
else:
    usage = tools.groupby("tool").agg(calls=("tool", "count"), avg_seconds=("seconds", "mean")).round(2)
    a, b = st.columns(2)
    with a:
        st.bar_chart(usage["calls"])
    with b:
        st.dataframe(usage)

# ---- Slowest and most expensive ----
st.subheader("Slowest 5 questions")
columns = ["time", "seconds", "total_tokens", "tool_calls"] + (["question"] if SHOW_QUESTIONS else [])
st.dataframe(summaries.sort_values("seconds", ascending=False).head(5)[columns],
             hide_index=True)

st.subheader("Latest 20 questions")
st.dataframe(summaries.sort_values("time", ascending=False).head(20)[columns],
             hide_index=True)
if not SHOW_QUESTIONS:
    st.caption("Question text is hidden here because chat saving is off (public host).")
