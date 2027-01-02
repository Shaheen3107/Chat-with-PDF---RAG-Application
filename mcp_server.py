"""
Stage 13 - MCP server.

MCP (Model Context Protocol) is a standard way for an AI app to call tools that live in
another program. This file turns your document search into three MCP tools:

    list_documents()                       -> the files and their page counts
    search_document(name, query)           -> the best matching passages (with page numbers)
    get_page(name, page)                   -> the full text of one page

Any MCP app (Claude Desktop, an MCP client script, ...) can then search YOUR documents.
No Groq key is needed: the server only searches, it never calls a language model.

Run it (from this folder):     python mcp_server.py
It waits for an MCP app to connect (it prints nothing, that is normal). Stop it with Ctrl+C.
To see it work without any other app, run:     python mcp_client_demo.py

Put your files in the "documents" folder (or set the DOCS_DIR environment variable).
"""
import contextlib
import functools
import os
import sys

from mcp.server.fastmcp import FastMCP

from agent import tool_get_page, tool_list_documents, tool_search_document
from rag_core import build_retriever

DOCS_DIR = os.environ.get("DOCS_DIR", "documents")
SUPPORTED = (".pdf", ".docx", ".pptx", ".txt")


def quiet(function):
    """Run function with print() sent to stderr. The server talks to the MCP app on stdout, so
    any stray print (rag_core prints page counts) would break the connection."""
    @functools.wraps(function)                        # keeps the tool's name, docs and inputs
    def wrapper(*args, **kwargs):
        with contextlib.redirect_stdout(sys.stderr):
            return function(*args, **kwargs)
    return wrapper


@quiet
def load_documents(folder=DOCS_DIR):
    documents = {}
    if not os.path.isdir(folder):
        print(f'Folder "{folder}" not found - starting with no documents.', file=sys.stderr)
        return documents
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(SUPPORTED):
            retriever, n_pages, n_chunks = build_retriever(os.path.join(folder, name), name)
            documents[name] = {"retriever": retriever, "n_pages": n_pages, "n_chunks": n_chunks}
            print(f"Loaded {name}: {n_pages} pages, {n_chunks} chunks", file=sys.stderr)
    return documents


def create_server(documents):
    """Build the MCP server around a dictionary of loaded documents."""
    server = FastMCP("chat-with-documents")

    def check(name):
        if name not in documents:
            return f"Error: no document called '{name}'. Available: {', '.join(documents) or 'none'}"
        return None

    @server.tool()
    @quiet
    def list_documents() -> str:
        """List the available documents and how many pages each has."""
        return tool_list_documents(documents) or "No documents are loaded."

    @server.tool()
    @quiet
    def search_document(name: str, query: str) -> str:
        """Search one document and return the best matching passages. Each passage starts with its
        [Document | page] header. Use a full, stand-alone query made of topic keywords."""
        return check(name) or tool_search_document(documents, name, query)

    @server.tool()
    @quiet
    def get_page(name: str, page: int) -> str:
        """Return the full text of one page (or slide) of a document."""
        return check(name) or tool_get_page(documents, name, page)

    return server


if __name__ == "__main__":
    # Messages go to stderr: on stdout the server talks to the MCP app, so nothing else may print there.
    create_server(load_documents()).run()    # stdio transport
