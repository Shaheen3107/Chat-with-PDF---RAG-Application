import os
import tempfile

import streamlit as st

from rag_core import ask, build_answer_chain, build_retriever, source_summary

st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="centered")

st.title("📄 Chat with PDF")
st.markdown("Upload any PDF and ask questions — hybrid RAG (semantic + keyword search) with page citations")
st.divider()

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("⚙️ Settings")
    groq_api_key = st.text_input("Enter Groq API Key", type="password", placeholder="gsk_...")
    st.markdown("Get free API key at [console.groq.com](https://console.groq.com)")
    search_mode = st.radio("Retrieval mode", ["hybrid", "semantic", "keyword"])
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF")
    st.markdown("2. App chunks it (each chunk keeps its page number)")
    st.markdown("3. Ask any question")
    st.markdown("4. Semantic + keyword search find the best chunks")
    st.markdown("5. Groq LLM answers and cites the pages")

def build_index(uploaded):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name
    try:
        return build_retriever(tmp_path, uploaded.name)
    finally:
        os.unlink(tmp_path)


# ---------- Upload ----------
uploaded_files = st.file_uploader(
    "Upload your PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload one or more PDFs — resume, research paper, notes, report",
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

    selected_name = st.selectbox("Ask about which document?", list(documents.keys()))
    retriever = documents[selected_name]["retriever"]
    st.session_state.setdefault("messages", [])
    st.divider()

    answer_chain = build_answer_chain(groq_api_key)

    # ---------- Chat ----------
    st.subheader("💬 Ask a Question")

    # Show earlier messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                pages_used = ", ".join(str(p) for p in message["sources"]["pages"])
                with st.expander(f"🔍 Sources — page(s) {pages_used}"):
                    for i, doc in enumerate(message["sources"]["docs"], start=1):
                        st.markdown(f"**Chunk {i} — page {doc['page']}**")
                        st.text(doc["text"])

    # New question
    if question := st.chat_input("Ask anything about your PDF..."):
        question_shown = f"*({selected_name})* {question}"
        st.session_state.messages.append({"role": "user", "content": question_shown})
        with st.chat_message("user"):
            st.markdown(question_shown)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, docs = ask(retriever, answer_chain, question, mode=search_mode)
            st.markdown(answer)

            sources = {
                "pages": source_summary(docs),
                "docs": [{"page": d.metadata["page"], "text": d.page_content} for d in docs],
            }
            pages_used = ", ".join(str(p) for p in sources["pages"])
            with st.expander(f"🔍 Sources — page(s) {pages_used}"):
                for i, doc in enumerate(sources["docs"], start=1):
                    st.markdown(f"**Chunk {i} — page {doc['page']}**")
                    st.text(doc["text"])

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

elif uploaded_files and not groq_api_key:
    st.warning("⚠️ Please enter your Groq API key in the sidebar to continue")
elif not uploaded_files and groq_api_key:
    st.info("📤 Please upload a PDF to get started")
else:
    st.info("👈 Enter your Groq API key in the sidebar, then upload a PDF")
