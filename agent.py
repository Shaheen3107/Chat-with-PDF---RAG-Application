"""The agent: the model asks for tools, our code runs them, the model answers.

Stage 2c: a loop with a step limit.
Stage 2d: four tools (list_documents, search_document, get_page, summarise_document).
Stage 2f: a stricter system prompt.
Stage 8: an optional web search tool (off unless allow_web=True).
"""
import json
import time
from datetime import datetime

from groq import BadRequestError

MODEL = "openai/gpt-oss-120b"

# One JSON line per step is appended here (it holds your questions: keep it out of GitHub).
LOG_FILE = "agent_log.jsonl"
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")

# How much document text we send to the model when summarising.
# Groq has a tokens-per-minute limit, so we keep this modest.
SUMMARY_MAX_CHARS = 8000

# What the model is told about each tool. The model never runs them itself.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the uploaded documents with their number of pages.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": "Search ONE uploaded document and return its most relevant passages. "
            "Use topic keywords as the query, not people's names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "File name of the document to search"},
                    "query": {"type": "string", "description": "What to search for"},
                },
                "required": ["name", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_page",
            "description": "Return the text of one page of a document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "File name of the document"},
                    "page": {"type": "integer", "description": "Page number, starting at 1"},
                },
                "required": ["name", "page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarise_document",
            "description": "Get a short summary of the topics in one document. "
            "Use it to learn what a whole document covers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "File name of the document"},
                },
                "required": ["name"],
            },
        },
    },
]

# Only given to the model when web search is switched on.
WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Search the internet. Use it ONLY for things the uploaded documents do not "
        "cover, such as general knowledge or recent information. Never put private details from "
        "the documents (names, phone numbers, emails, addresses) in the query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to search for"}},
            "required": ["query"],
        },
    },
}


def build_system_prompt(documents, allow_web=False):
    names = ", ".join(documents)
    if allow_web:
        ending = (
            "- Answer from the documents first. Use search_web only when the documents do not "
            "cover the question, or the person asks you to look something up online.\n"
            "- A web query leaves this computer: never put private details from the documents "
            "(names, phone numbers, emails, addresses) in it.\n"
            "- Facts from the web: start that part with \"From the web:\" and cite the link like "
            "(web: https://example.com). Never mix web facts with facts from the documents.\n"
            "- If neither the documents nor the web results contain the answer, say "
            '"I don\'t know."'
        )
    else:
        ending = (
            "- If the results do not contain the answer, say "
            '"I don\'t know based on the provided documents."'
        )
    return (
        "You answer questions about uploaded documents using tools.\n"
        f"Available documents: {names}.\n"
        "Rules:\n"
        "- Do not use tools for greetings or small talk.\n"
        "- Search with topic keywords, never with people's names.\n"
        "- For a question about one document, search that document.\n"
        "- For a comparison, or for what a document covers, lacks or how two documents differ, "
        "call summarise_document on each document FIRST, then search for details.\n"
        "- If the question refers to something said earlier (he, she, it, that, the second one), "
        "rewrite it as a full stand-alone query before you search.\n"
        "- Write formulas in plain text, not LaTeX.\n"
        "- Use get_page when you need the full text of a page you already found.\n"
        "- Answer only from the tool results. After each fact, cite the page like (p.2).\n"
        + ending
    )


# --------------------------------------------------------------------------
# Logging: time and tokens for every step
# --------------------------------------------------------------------------
def write_log(record):
    """Append one line to the log file. Logging must never break an answer."""
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


def usage_of(response):
    """Token counts from a Groq response (zeros if the response has none)."""
    usage = getattr(response, "usage", None)
    return {key: (getattr(usage, key, 0) or 0) for key in TOKEN_KEYS}


def call_model(client, run, label, **kwargs):
    """One model call, timed. Adds its tokens to the running totals and logs it."""
    start = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    seconds = time.perf_counter() - start

    usage = usage_of(response)
    run["model_calls"] += 1
    for key in TOKEN_KEYS:
        run[key] += usage[key]

    write_log(
        {"question": run["question"], "type": "model", "label": label,
         "seconds": round(seconds, 2), **usage}
    )
    return response


# --------------------------------------------------------------------------
# The tools themselves (plain Python)
# --------------------------------------------------------------------------
def _chunks_of(documents, doc_name):
    """All chunks of a document, in reading order."""
    chunks = documents[doc_name]["retriever"].chunks
    return sorted(chunks, key=lambda c: c.metadata["chunk_id"])


def tool_list_documents(documents):
    lines = [f"{name} ({info.get('n_pages', '?')} pages)" for name, info in documents.items()]
    return "\n".join(lines)


def tool_search_document(documents, doc_name, query):
    chunks = documents[doc_name]["retriever"].retrieve(query)
    return "\n\n".join(chunk.page_content for chunk in chunks)


def tool_get_page(documents, doc_name, page):
    chunks = [c for c in _chunks_of(documents, doc_name) if c.metadata["page"] == page]
    if not chunks:
        n_pages = documents[doc_name].get("n_pages", "?")
        return f"Error: page {page} not found in {doc_name}. It has {n_pages} pages."
    return "\n\n".join(chunk.page_content for chunk in chunks)


def tool_search_web(query):
    """Top web results as text. Uses the free `ddgs` package (no key needed)."""
    if not query.strip():
        return "Error: the search query is empty."
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        results = DDGS().text(query, max_results=5)
    except ImportError:
        return "Error: web search is not installed. Run: pip install ddgs"
    except Exception as error:
        return f"Error: the web search failed ({str(error)[:100]})."
    if not results:
        return "No web results found."
    lines = []
    for r in results:
        lines.append(f"{r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}")
    return "\n\n".join(lines)


def tool_summarise_document(client, run, documents, doc_name):
    text = "\n\n".join(chunk.page_content for chunk in _chunks_of(documents, doc_name))
    text = text[:SUMMARY_MAX_CHARS]
    response = call_model(
        client,
        run,
        "summarise_document",
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Summarise the text in at most 150 words. List its main topics "
                "and skills. Use only the text. Keep page markers like (p.2) when you can.",
            },
            {"role": "user", "content": text},
        ],
    )
    return response.choices[0].message.content


def run_tool(client, run, documents, tool_name, arguments_json, allow_web=False):
    """Run one tool call and return its result as text."""
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError:
        return "Error: the tool arguments were not valid JSON."

    if tool_name == "list_documents":
        return tool_list_documents(documents)

    if tool_name == "search_web":
        if not allow_web:
            return "Error: web search is switched off."
        return tool_search_web(args.get("query", ""))

    if tool_name not in ("search_document", "get_page", "summarise_document"):
        return f"Error: unknown tool {tool_name}"

    doc_name = args.get("name")
    if doc_name not in documents:
        return f"Error: no document named {doc_name}. Available: {', '.join(documents)}"

    if tool_name == "search_document":
        return tool_search_document(documents, doc_name, args.get("query", ""))

    if tool_name == "get_page":
        try:
            page = int(args.get("page"))
        except (TypeError, ValueError):
            return "Error: page must be a whole number."
        return tool_get_page(documents, doc_name, page)

    return tool_summarise_document(client, run, documents, doc_name)


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------
def run_agent(client, documents, question, history=None, max_steps=5, allow_web=False):
    """Returns (answer, steps, stats).

    steps = every tool call that was made (with its seconds).
    stats = totals for this question: seconds, model calls, tool calls and tokens.
    `history` = the last few chat messages as {"role", "content"} dicts, so the model
    can understand follow-up questions.
    `allow_web` = let the model use the search_web tool (off by default).
    """
    messages = (
        [{"role": "system", "content": build_system_prompt(documents, allow_web)}]
        + list(history or [])
        + [{"role": "user", "content": question}]
    )
    tools = TOOLS + [WEB_TOOL] if allow_web else TOOLS
    steps = []
    run = {
        "question": question,
        "model_calls": 0,
        "tool_calls": 0,
        "seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    started = time.perf_counter()

    def finish(answer):
        run["seconds"] = round(time.perf_counter() - started, 2)
        run["tool_calls"] = len(steps)
        write_log({"type": "summary", **run})
        return answer, steps, run

    for _ in range(max_steps):
        response = call_model(
            client, run, "decide", model=MODEL, messages=messages, tools=tools
        )
        message = response.choices[0].message

        # No tool requested: this is the final answer.
        if not message.tool_calls:
            return finish(message.content)

        # Put the model's request into the conversation...
        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in message.tool_calls
                ],
            }
        )

        # ...run each requested tool (timed), and add each result under the same call id.
        for call in message.tool_calls:
            tool_start = time.perf_counter()
            result = run_tool(
                client, run, documents, call.function.name, call.function.arguments, allow_web
            )
            seconds = round(time.perf_counter() - tool_start, 2)
            steps.append(
                {
                    "tool": call.function.name,
                    "arguments": call.function.arguments,
                    "result_chars": len(result),
                    "seconds": seconds,
                }
            )
            write_log(
                {"question": question, "type": "tool", "tool": call.function.name,
                 "arguments": call.function.arguments, "result_chars": len(result),
                 "seconds": seconds}
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # Step limit reached: tell the model to answer with what it already has.
    messages.append(
        {
            "role": "user",
            "content": "You have used all your tool calls. Answer now using only what you "
            "found above. Do not call any tool.",
        }
    )
    try:
        final = call_model(client, run, "final", model=MODEL, messages=messages)
        return finish(final.choices[0].message.content)
    except BadRequestError:
        return finish("I could not finish the answer within the step limit.")
