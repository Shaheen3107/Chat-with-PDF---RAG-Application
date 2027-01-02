"""
Stage 6 - FastAPI service.

Start (from this folder):   uvicorn api:app --reload
Then open:                  http://127.0.0.1:8000/docs      (click "Try it out")

Put your PDF / Word / PowerPoint / text files in a folder called "documents"
next to this file. They are read once, when the service starts.
The Groq key is read from the GROQ_API_KEY environment variable - it is never
written in the code and never stored in the Docker image.
"""
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from groq import Groq
from pydantic import BaseModel, Field

from agent import run_agent
from rag_core import ask, build_answer_chain, build_retriever, source_summary

DOCS_DIR = os.environ.get("DOCS_DIR", "documents")
SUPPORTED = (".pdf", ".docx", ".pptx", ".txt")

state = {"documents": {}, "client": None, "chain": None}


@asynccontextmanager
async def lifespan(app):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")

    documents = {}
    if os.path.isdir(DOCS_DIR):
        for name in sorted(os.listdir(DOCS_DIR)):
            if name.lower().endswith(SUPPORTED):
                path = os.path.join(DOCS_DIR, name)
                retriever, n_pages, n_chunks = build_retriever(path, name)
                documents[name] = {"retriever": retriever, "n_pages": n_pages, "n_chunks": n_chunks}
                print(f"Loaded {name}: {n_pages} pages, {n_chunks} chunks")
    else:
        print(f'Folder "{DOCS_DIR}" not found - starting with no documents.')

    state["documents"] = documents
    state["client"] = Groq(api_key=api_key)
    state["chain"] = build_answer_chain(api_key)
    yield


app = FastAPI(title="Chat with Documents API", version="1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="Your question")
    mode: str = Field("agent", pattern="^(agent|normal)$",
                      description="agent = searches all documents; normal = searches one document")
    document: Optional[str] = Field(None, description="File name. Needed in normal mode when there is more than one document")
    search_mode: str = Field("hybrid", pattern="^(hybrid|semantic|keyword)$", description="Normal mode only")


@app.get("/health")
def health():
    return {"status": "ok", "documents_loaded": len(state["documents"])}


@app.get("/documents")
def list_documents():
    return [
        {"name": name, "pages": info["n_pages"], "chunks": info["n_chunks"]}
        for name, info in state["documents"].items()
    ]


@app.post("/ask")
def ask_question(request: AskRequest):
    documents = state["documents"]
    if not documents:
        raise HTTPException(400, f'No documents loaded. Put files in the "{DOCS_DIR}" folder and restart.')

    try:
        if request.mode == "normal":
            name = request.document
            if name is None and len(documents) == 1:
                name = next(iter(documents))
            if name is None:
                raise HTTPException(400, "Normal mode needs a document name. See GET /documents.")
            if name not in documents:
                raise HTTPException(404, f"Document not found: {name}. See GET /documents.")
            answer, docs = ask(documents[name]["retriever"], state["chain"], request.question,
                               mode=request.search_mode)
            return {"answer": answer, "mode": "normal", "document": name, "pages": source_summary(docs)}

        answer, steps, stats = run_agent(state["client"], documents, request.question)
        return {"answer": answer, "mode": "agent", "steps": steps, "stats": stats}

    except HTTPException:
        raise
    except Exception as error:
        text = str(error)
        if "429" in text or "rate limit" in text.lower():
            raise HTTPException(429, "Groq rate limit reached. Try again later.")
        raise HTTPException(502, f"The model call failed: {text[:200]}")
