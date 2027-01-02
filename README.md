# CiteCrew: Agentic RAG with page citations

Ask questions about your own documents (PDF, Word, PowerPoint, text) and get answers with file and page citations. The project started as a simple RAG app and grew step by step into an agentic one: a tool-calling agent, a LangGraph pipeline, a multi-agent team, a browser agent and an MCP server. Every claim below was measured or tested on my own machine.

## What it does

**Four ways to answer** (choose in the sidebar)

| Mode | How it works |
|---|---|
| Normal | One retrieval, one answer. Fast. You pick the document. |
| Agent | The model chooses tools (list documents, search a document, get a page, summarise, optional web search) in a loop of up to 5 steps. It can compare documents. |
| Graph | A LangGraph pipeline: plan, parallel research, answer, then a second model judges the answer against the evidence and may trigger one rewrite. |
| Team | Multi-agent: a supervisor sends the question to a documents agent (the Graph pipeline), a website agent (the browser agent), or both. A writer merges their reports and keeps the sources apart. |

**Retrieval**
- Semantic search (ChromaDB + `all-MiniLM-L6-v2` embeddings) and keyword search (BM25), merged with Reciprocal Rank Fusion. 1000-character chunks with 100 overlap. Every chunk carries its document name and page number.
- Optional cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

**Documents**: PDF, Word, PowerPoint and text files. Scanned PDF pages are read with OCR (RapidOCR, optional install).

**App features**: several documents at once, saved chats with Word and text download and delete, a Monitoring page (seconds, tokens and tool use per question), a "limit reached" box with a countdown and a Try now button when the free Groq limit is hit.

**Other parts**
- FastAPI service (`/health`, `/documents`, `/ask`) with an optional `X-API-Key` password, packaged with Docker (image built and run locally, 2.95 GB).
- MCP server that offers three document tools to any MCP app.
- Browser agent (goal, navigate, done) built on Playwright.

**Honest answers**: if the documents do not contain the answer, it says "I don't know based on the provided documents." In Graph mode a judge model checks every claim and the answer is flagged if a claim is unsupported.

## Results

Test documents: `KNN.pdf` (6 pages, 6 chunks) and my own ML notes as a Word file (37 pages, 144 chunks). The test sets are small and answers are checked by keyword, so treat the numbers as indicative, not as a benchmark.

### Answer quality and speed (Normal vs Agent vs Graph)

17 questions: 13 about one document, 2 comparing both documents, 2 whose answer is not in the documents.

| Question type | Normal | Agent | Graph |
|---|---|---|---|
| 13 single-document questions: correct | 13/13 | 13/13 | 13/13 |
| Average time per question | 5.8 s | about 33.5 s | 2.6 s |
| Average tokens per question | not logged | 6,681 | 3,865 |
| 4 cross-document and not-in-documents questions: correct | n/a | 4/4 (about 116 s and 10,700 tokens per question) | 4/4 (about 2.8 s and 3,202 tokens per question) |

- Agent mode is about 6 times slower with the same accuracy on single-document questions, so Normal mode is the better choice for them.
- Agent and Graph modes both passed the questions that compare documents, and both answered "I don't know" for the two out-of-scope questions.
- Graph mode used about 42% fewer tokens than Agent mode on single-document questions, with the same score.
- Times are not a like-for-like comparison with Graph mode: its run was made later, with a 20-second pause between questions instead of 3, so it was less likely to wait on rate limits.
- Caveats: the questions are few; one Agent pass (Q2) was weak, because it answered from the notes instead of the PDF; retry waits after Groq rate limits inflate some timings.

### Retrieval (4 modes)

13 questions, each with a gold phrase that the retrieved chunks must contain.

| Mode | Hit@1 | Hit@3 | Hit@6 | MRR | ms per query |
|---|---|---|---|---|---|
| semantic | 0.54 | 0.92 | 1.00 | 0.72 | 34 |
| keyword | 0.77 | 0.92 | 1.00 | 0.86 | 1 |
| hybrid | 0.62 | 1.00 | 1.00 | 0.79 | 33 |
| rerank | 0.69 | 1.00 | 1.00 | 0.85 | 1250 |

- Hybrid is the default: it always finds the right chunk in the top 3.
- Reranking improves the ranking a little (MRR 0.79 to 0.85) but takes about 1.2 seconds per query instead of under 0.05 seconds, so it is optional.
- Keyword search does well here because my questions share words with the notes. Semantic search would matter more with differently worded questions.
- Honest note: after the first run I widened the gold phrase of one question (Q7) to two accepted phrases because the first label was too narrow. The table above uses the corrected label.

### Not yet measured
Team mode was tested by hand on real questions but is not in the tables above yet.

## Run it

```
pip install -r requirements.txt
$env:GROQ_API_KEY="your-key"       # PowerShell; or paste the key in the sidebar
streamlit run app.py
```

The free Groq tier limits requests per model per minute and per day (about 100 per day per model when I tested). Agent mode uses about 5 requests per question, Graph about 3, Team up to about 7. When the limit is hit, the app shows a countdown.

Optional extras:
- OCR for scanned PDFs: `pip install rapidocr-onnxruntime pypdfium2`
- Website agent (Team mode, browser agent): `pip install playwright` then `playwright install chromium`
- MCP: `pip install "mcp<2"`

## API and Docker

```
uvicorn api:app --port 8000        # interactive docs at http://127.0.0.1:8000/docs
docker build -t chat-with-docs .
docker run -p 8000:8000 -e GROQ_API_KEY=your-key -v "${PWD}/documents:/app/documents" chat-with-docs
```

`-v` shares your local `documents` folder with the container. Set `API_TOKEN` to require an `X-API-Key` header. Docker was tested locally only; it is not deployed to a cloud host.

## MCP server

```
python mcp_client_demo.py
```

`mcp_server.py` offers `list_documents`, `search_document` and `get_page` over MCP (stdio). The demo script connects to it as a client, lists the tools and calls each one. It needs no Groq key.

## Browser agent

```
python browser_agent.py "Find the author of the first quote and say when he was born" https://quotes.toscrape.com --show
```

A real headless browser (Playwright) opens the start page. The model reads the page text and numbered links, opens links, and calls `done` with an answer and its source. Built-in safety rules:
- It can only visit the start site (same domain); other addresses are refused.
- It only reads: no typing, no forms, no logins, no downloads.
- Page text is treated as data, not instructions (websites can try to trick an agent).
- Step limit of 8.

On the practice site above it answered correctly in 2 model calls (about 16 s, 2,713 tokens).

## Evaluation scripts

- `python evaluate.py`: the 17-question Normal vs Agent test. It saves every answer and resumes if Groq's daily limit stops it.
- `python evaluate_graph.py`: the same 17 questions and checker in Graph mode. It also resumes after a daily limit.
- `python retrieval_eval.py`: compares the four retrieval modes. It needs no API key.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app (Normal, Agent, Graph, Team) |
| `rag_core.py` | Loading, chunking, retrieval, reranking |
| `loaders.py` | Word, PowerPoint and text loaders, OCR |
| `agent.py` | Tool-calling agent in plain Python |
| `graph_agent.py` | LangGraph pipeline: plan, parallel research, answer, judge |
| `multi_agent.py` | Team mode: supervisor, documents agent, website agent, writer |
| `browser_agent.py` | Browser agent (Playwright) |
| `mcp_server.py`, `mcp_client_demo.py` | MCP server and demo client |
| `api.py`, `Dockerfile` | FastAPI service and Docker image |
| `pages/Monitoring.py` | Monitoring page |
| `evaluate.py`, `evaluate_graph.py`, `retrieval_eval.py` | Evaluation scripts |

## Limits and lessons

- Only text is read. Charts, images and tables inside Word or PowerPoint files are ignored or may be scrambled. OCR handles scanned PDF pages only.
- Indexes live in memory and are rebuilt on every upload.
- The test sets are small. The accuracy numbers show the trend, not a benchmark.
- Free-tier Groq limits shaped the design: Graph mode uses a small model for planning and judging and the larger model only for the answer.
- Web search (Agent mode) is off by default and sends only the search words, never document text. Document text and the browser agent never meet: the website agent only receives a goal and a start address.
- The website agent should only be used on public sites that do not need a login.
