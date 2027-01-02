import io
import json
import os
import re
import tempfile
import time
from datetime import datetime

import streamlit as st
from docx import Document
from groq import Groq

from agent import run_agent
from rag_core import ask, build_answer_chain, build_retriever, source_summary

st.set_page_config(page_title="CiteCrew", page_icon="📄", layout="centered")

# ---------- Saved chats ----------
# Chats are saved to disk ONLY if a folder named "chat_history" exists next to app.py.
# On your own computer: create that folder once and chats are saved automatically.
# On a public host the folder does not exist (git does not keep empty folders), so
# nothing is stored and visitors' questions stay private.
CHAT_DIR = "chat_history"


def saving_enabled():
    return os.path.isdir(CHAT_DIR)


def new_chat_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_chat():
    messages = st.session_state.messages
    if not saving_enabled() or not messages:
        return
    first_question = next((m["content"] for m in messages if m["role"] == "user"), "Chat")
    data = {
        "id": st.session_state.chat_id,
        "title": first_question[:60],
        "messages": messages,
    }
    try:
        path = os.path.join(CHAT_DIR, f"{st.session_state.chat_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    except OSError:
        pass  # saving must never break the chat


def list_saved_chats():
    """Saved chats, newest first, as a list of (chat_id, title)."""
    chats = []
    if saving_enabled():
        for name in sorted(os.listdir(CHAT_DIR), reverse=True):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(CHAT_DIR, name), encoding="utf-8") as f:
                    data = json.load(f)
                chats.append((data["id"], data.get("title", data["id"])))
            except (OSError, ValueError, KeyError):
                continue
    return chats


def start_new_chat():
    st.session_state.messages = []
    st.session_state.chat_id = new_chat_id()


def open_saved_chat(chat_id):
    try:
        with open(os.path.join(CHAT_DIR, f"{chat_id}.json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return
    st.session_state.messages = data["messages"]
    st.session_state.chat_id = chat_id


def ask_delete(chat_id):
    st.session_state.confirm_delete = chat_id


def cancel_delete():
    st.session_state.confirm_delete = None


def delete_chat(chat_id):
    """Remove a saved chat file. If it is the chat on screen, start a fresh one."""
    try:
        os.remove(os.path.join(CHAT_DIR, f"{chat_id}.json"))
    except OSError:
        pass
    if st.session_state.chat_id == chat_id:
        start_new_chat()
    st.session_state.confirm_delete = None


def friendly_error(error):
    """A short message for a Groq limit error, or None for any other error."""
    text = str(error)
    if isinstance(error, ImportError) and "langgraph" in text:
        return "Graph mode needs one more package. Stop the app, run: pip install langgraph, then start it again."
    if "429" not in text and "rate limit" not in text.lower():
        return None
    wait = re.search(r"try again in (\d[\w.]*?)\.(?:\s|$)", text)
    wait_text = f" Try again in about {wait.group(1)}." if wait else " Try again later."
    if "per day" in text:
        what = "Groq's free daily limit is used up (it counts every question, in both modes)."
    else:
        what = "Groq's free limit for this minute is reached."
    return f"\u23f3 {what}{wait_text} Your question was not saved."


def wait_seconds(text):
    """Seconds Groq asks us to wait, read from 'try again in 14m24s'. 60 if unknown."""
    found = re.search(r"try again in ([0-9hms.]+?)\.?(?:\s|$)", text)
    if not found:
        return 60
    total = 0.0
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)([hms])", found.group(1)):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return max(total, 1) if total else 60


def limit_reason(text):
    """Why the limit was hit (no wait time; the countdown shows that)."""
    if "per day" in text:
        return "Groq's free daily limit is used up. It counts every question, in both modes."
    return "Groq's free limit for this minute is reached."


def is_limit_error(error):
    text = str(error)
    return "429" in text or "rate limit" in text.lower()


def format_wait(seconds):
    seconds = int(seconds + 0.999)
    h, rest = divmod(seconds, 3600)
    m, sec = divmod(rest, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def try_now():
    st.session_state.retry_question = st.session_state.get("limit_question")
    st.session_state.limit_until = None


def show_limit_box():
    """Claude-style 'limit reached' box. True while the user still has to wait."""
    until = st.session_state.get("limit_until")
    if until is None:
        return False
    remaining = until - time.time()
    if remaining > 0:
        reason = st.session_state.get("limit_text", "")
        if hasattr(st, "fragment"):
            @st.fragment(run_every=1)
            def countdown():
                left = until - time.time()
                if left <= 0:
                    st.rerun()
                st.warning(f"\u23f3 **Limit reached.** {reason}\n\nYou can ask again in **{format_wait(left)}**.")
            countdown()
        else:
            st.warning(f"\u23f3 **Limit reached.** {reason}\n\nYou can ask again in about **{format_wait(remaining)}**.")
            st.button("Check again")
        st.chat_input("Limit reached, please wait...", disabled=True)
        return True
    st.success("\u2705 The wait is over. You can ask again.")
    st.button("\U0001f504 Try now", on_click=try_now, type="primary")
    st.chat_input("Press Try now to ask again...", disabled=True)
    return True


def chat_as_text(messages):
    lines = []
    for m in messages:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content']}\n")
    return "\n".join(lines)


def add_formatted_text(paragraph, text):
    """Add text to a Word paragraph; **double stars** become bold."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            paragraph.add_run(part).bold = (i % 2 == 1)


def add_markdown(doc, text):
    """Write an answer into the Word file: bullets, numbered lines, tables and bold."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("|"):                      # a table: collect all its rows
            table_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):   # skip the |---|---| line
                    table_rows.append(cells)
                i += 1
            if table_rows:
                width = max(len(r) for r in table_rows)
                table = doc.add_table(rows=len(table_rows), cols=width)
                table.style = "Table Grid"
                for r, row in enumerate(table_rows):
                    for c in range(width):
                        cell = table.cell(r, c)
                        cell.text = ""
                        add_formatted_text(cell.paragraphs[0], row[c] if c < len(row) else "")
                        if r == 0:
                            for run in cell.paragraphs[0].runs:
                                run.bold = True
            continue
        stripped = line.strip()
        if not stripped:
            pass
        elif re.match(r"^[-*\u2022] ", stripped):
            add_formatted_text(doc.add_paragraph(style="List Bullet"), stripped[2:])
        elif re.match(r"^\d+[.)] ", stripped):
            add_formatted_text(doc.add_paragraph(style="List Number"), re.sub(r"^\d+[.)] ", "", stripped))
        else:
            add_formatted_text(doc.add_paragraph(), stripped)
        i += 1


def chat_as_docx(messages):
    """The whole chat as a Word file (returned as bytes)."""
    doc = Document()
    doc.add_heading("CiteCrew", level=1)
    doc.add_paragraph(datetime.now().strftime("Saved on %d %B %Y, %H:%M"))
    for m in messages:
        if m["role"] == "user":
            doc.add_heading("Question", level=2)
            doc.add_paragraph(m["content"])
        else:
            doc.add_heading("Answer", level=2)
            add_markdown(doc, m["content"])
            if m.get("sources"):
                pages = ", ".join(str(p) for p in m["sources"]["pages"])
                note = doc.add_paragraph()
                note.add_run(f"Sources: page(s) {pages}").italic = True
            elif m.get("steps") is not None:
                note = doc.add_paragraph()
                note.add_run(f"Agent used {len(m['steps'])} tool call(s)").italic = True
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def saved_chat_files(chat_id, modified):
    """Word and text versions of a saved chat. 'modified' only makes the cache refresh when the chat changes."""
    try:
        with open(os.path.join(CHAT_DIR, f"{chat_id}.json"), encoding="utf-8") as f:
            messages = json.load(f)["messages"]
    except (OSError, ValueError, KeyError):
        return None, None
    return chat_as_docx(messages), chat_as_text(messages)


st.session_state.setdefault("messages", [])
st.session_state.setdefault("chat_id", new_chat_id())
st.session_state.setdefault("confirm_delete", None)
st.session_state.setdefault("limit_until", None)


# ---------- Showing messages ----------
def show_sources(sources):
    pages_used = ", ".join(str(p) for p in sources["pages"])
    with st.expander(f"🔍 Sources — page(s) {pages_used}"):
        for i, doc in enumerate(sources["docs"], start=1):
            st.markdown(f"**Chunk {i} — page {doc['page']}**")
            st.text(doc["text"])


def show_steps(steps, stats=None):
    with st.expander(f"🛠️ Agent steps — {len(steps)} tool call(s)"):
        if not steps:
            st.write("No tools were used.")
        for i, step in enumerate(steps, start=1):
            st.markdown(f"**Step {i}:** `{step['tool']}` {step['arguments']}")
            st.caption(f"{step['result_chars']} characters returned · {step['seconds']} s")
    if stats:
        st.caption(
            f"⏱️ {stats['seconds']} s · {stats['model_calls']} model calls · "
            f"{stats['tool_calls']} tool calls · {stats['total_tokens']} tokens "
            f"({stats['prompt_tokens']} in, {stats['completion_tokens']} out)"
        )


def render_history():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])
            if "steps" in message:
                show_steps(message["steps"], message.get("stats"))


st.title("📄 CiteCrew")
st.markdown("Upload documents and ask questions — hybrid RAG (semantic + keyword search) with page citations")
st.divider()

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("⚙️ Settings")
    groq_api_key = st.text_input("Enter Groq API Key", type="password", placeholder="gsk_...")
    st.markdown("Get free API key at [console.groq.com](https://console.groq.com)")
    answer_mode = st.radio(
        "Mode",
        ["Normal", "Agent", "Graph", "Team"],
        help="Normal: you pick one document and it is searched once. "
        "Agent: the model chooses which tools to use and can search more than once. "
        "Graph: a fixed pipeline - plan, search in parallel, answer, then a second model checks the answer. "
        "Team: a supervisor sends the question to a documents agent, a website agent, or both, and a writer combines their reports.",
    )
    website_url = ""
    if answer_mode == "Team":
        website_url = st.text_input(
            "🌐 Website for the website agent (optional)",
            placeholder="https://example.com",
            help="The website agent can only read this one site. It never logs in or fills forms. "
            "Needs: pip install playwright, then: playwright install chromium. Leave empty to use only your documents.",
        )
    search_mode = st.radio("Retrieval mode (Normal mode)", ["hybrid", "semantic", "keyword", "rerank"])
    allow_web = st.checkbox(
        "🌐 Allow web search (Agent mode)",
        help="Lets the agent search the internet when your documents do not have the answer. "
        "Its search words are sent to the internet, so keep it off for private documents. "
        "You can see every search in the agent steps.",
    )

    st.divider()
    st.subheader("💬 Chats")
    st.button("➕ New chat", on_click=start_new_chat)

    saved_chats = list_saved_chats()
    if saved_chats:
        with st.expander(f"📜 Past chats ({len(saved_chats)})"):
            for chat_id, title in saved_chats[:30]:   # newest 30
                when = f"{chat_id[6:8]}/{chat_id[4:6]} {chat_id[9:11]}:{chat_id[11:13]}"
                if st.session_state.confirm_delete == chat_id:
                    st.caption(f"Delete \u201c{title}\u201d? This cannot be undone.")
                    yes_col, no_col = st.columns(2)
                    yes_col.button("Yes, delete", key=f"yes_{chat_id}", on_click=delete_chat, args=(chat_id,))
                    no_col.button("Cancel", key=f"no_{chat_id}", on_click=cancel_delete)
                    continue
                open_col, menu_col = st.columns([5, 1])
                with open_col:
                    st.button(
                        f"{when} — {title}",
                        key=f"open_{chat_id}",
                        on_click=open_saved_chat,
                        args=(chat_id,),
                    )
                with menu_col:
                    # The three-dot menu needs Streamlit 1.32 or newer; older versions skip it.
                    if not hasattr(st, "popover"):
                        continue
                    with st.popover("⋮"):
                        modified = os.path.getmtime(os.path.join(CHAT_DIR, f"{chat_id}.json"))
                        word_data, text_data = saved_chat_files(chat_id, modified)
                        if word_data:
                            st.download_button(
                                "📄 Download as Word",
                                data=word_data,
                                file_name=f"chat_{chat_id}.docx",
                                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                key=f"word_{chat_id}",
                            )
                            st.download_button(
                                "⬇️ Download this chat",
                                data=text_data,
                                file_name=f"chat_{chat_id}.txt",
                                mime="text/plain",
                                key=f"text_{chat_id}",
                            )
                        st.button(
                            "\U0001F5D1\uFE0F Delete chat",
                            key=f"delete_{chat_id}",
                            on_click=ask_delete,
                            args=(chat_id,),
                        )

    # When chats are saved, every past chat has its own ⋮ menu with these downloads.
    # Show these two buttons only where that menu is missing (hosted app, or an old Streamlit).
    if not saving_enabled() or not hasattr(st, "popover"):
        st.download_button(
            "⬇️ Download this chat",
            data=chat_as_text(st.session_state.messages),
            file_name=f"chat_{st.session_state.chat_id}.txt",
            mime="text/plain",
            disabled=not st.session_state.messages,
        )
        st.download_button(
            "📄 Download as Word",
            data=chat_as_docx(st.session_state.messages) if st.session_state.messages else b"",
            file_name=f"chat_{st.session_state.chat_id}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            disabled=not st.session_state.messages,
        )


    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Upload PDF, Word, PowerPoint or text files")
    st.markdown("2. App chunks it (each chunk keeps its page number)")
    st.markdown("3. Ask any question")
    st.markdown("4. Semantic + keyword search find the best chunks")
    st.markdown("5. Groq LLM answers and cites the pages")


def build_index(uploaded):
    ending = os.path.splitext(uploaded.name)[1].lower()   # .pdf, .docx, .pptx or .txt
    with tempfile.NamedTemporaryFile(delete=False, suffix=ending) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name
    try:
        return build_retriever(tmp_path, uploaded.name)
    finally:
        os.unlink(tmp_path)


# ---------- Upload ----------
uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "pptx", "txt"],
    accept_multiple_files=True,
    help="PDF, Word, PowerPoint or text files — only text is read, not images or charts",
)

if uploaded_files and groq_api_key:

    documents = st.session_state.setdefault("documents", {})

    # Build an index only for files that are new or changed.
    for f in uploaded_files:
        key = (f.name, f.size)
        if documents.get(f.name, {}).get("key") != key:
            with st.spinner(f"Processing {f.name} — this may take a moment..."):
                retriever, n_pages, n_chunks = build_index(f)
            documents[f.name] = {
                "key": key,
                "retriever": retriever,
                "n_pages": n_pages,
                "n_chunks": n_chunks,
            }

    # Forget documents that were removed from the uploader.
    uploaded_names = [f.name for f in uploaded_files]
    for name in list(documents):
        if name not in uploaded_names:
            del documents[name]

    for name, info in documents.items():
        st.success(f"✅ {name} — {info['n_pages']} pages, {info['n_chunks']} chunks ready")

    if answer_mode == "Normal":
        selected_name = st.selectbox("Ask about which document?", list(documents.keys()))
        retriever = documents[selected_name]["retriever"]
    st.divider()

    answer_chain = build_answer_chain(groq_api_key)

    # ---------- Chat ----------
    st.subheader("💬 Ask a Question")
    render_history()

    # New question
    question = st.session_state.pop("retry_question", None)
    if question is None and not show_limit_box():
        question = st.chat_input("Ask anything about your documents...")
    if question:
        # The last few messages, taken BEFORE the new question is added.
        # The agent uses them to understand follow-up questions.
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-6:]
        ]

        if answer_mode == "Normal":
            question_shown = f"*({selected_name})* {question}"
        else:
            question_shown = question
        st.session_state.messages.append({"role": "user", "content": question_shown})
        with st.chat_message("user"):
            st.markdown(question_shown)

        with st.chat_message("assistant"):
            try:
                if answer_mode == "Normal":
                    with st.spinner("Thinking..."):
                        answer, docs = ask(retriever, answer_chain, question, mode=search_mode)
                    st.markdown(answer)
                    sources = {
                        "pages": source_summary(docs),
                        "docs": [{"page": d.metadata["page"], "text": d.page_content} for d in docs],
                    }
                    show_sources(sources)
                    new_message = {"role": "assistant", "content": answer, "sources": sources}
                elif answer_mode == "Graph":
                    from graph_agent import run_graph_agent
                    with st.spinner("Planning, searching and checking the answer..."):
                        client = Groq(api_key=groq_api_key)
                        answer, steps, stats = run_graph_agent(client, documents, question, history=history)
                    st.markdown(answer)
                    show_steps(steps, stats)
                    new_message = {
                        "role": "assistant",
                        "content": answer,
                        "steps": steps,
                        "stats": stats,
                    }
                elif answer_mode == "Team":
                    from multi_agent import run_team
                    with st.spinner("The team is working — this can take a minute or two..."):
                        client = Groq(api_key=groq_api_key)
                        answer, steps, stats = run_team(client, documents, question, website_url=website_url, history=history)
                    st.markdown(answer)
                    show_steps(steps, stats)
                    new_message = {
                        "role": "assistant",
                        "content": answer,
                        "steps": steps,
                        "stats": stats,
                    }
                else:
                    with st.spinner("The agent is working — this can take up to a minute..."):
                        client = Groq(api_key=groq_api_key)
                        answer, steps, stats = run_agent(
                            client, documents, question, history=history, allow_web=allow_web
                        )
                    st.markdown(answer)
                    show_steps(steps, stats)
                    new_message = {
                        "role": "assistant",
                        "content": answer,
                        "steps": steps,
                        "stats": stats,
                    }
            except Exception as error:
                if is_limit_error(error):
                    st.session_state.messages.pop()   # remove the question that got no answer
                    text = str(error)
                    st.session_state.limit_until = time.time() + wait_seconds(text)
                    st.session_state.limit_question = question
                    st.session_state.limit_text = limit_reason(text)
                    st.rerun()
                message = friendly_error(error)
                if message is None:
                    raise
                st.error(message)
                st.session_state.messages.pop()
                st.stop()

        st.session_state.messages.append(new_message)
        save_chat()

else:
    # No documents or no key yet: a saved chat can still be read.
    if st.session_state.messages:
        st.subheader("💬 Saved chat")
        render_history()
        st.divider()
    if uploaded_files and not groq_api_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar to continue")
    elif not uploaded_files and groq_api_key:
        st.info("📤 Please upload a document to get started")
    else:
        st.info("👈 Enter your Groq API key in the sidebar, then upload a document")
