"""
Shows the MCP server working, without needing Claude Desktop.

This script acts as an MCP app: it starts mcp_server.py, asks which tools it offers,
and calls them. Run it from this folder:   python mcp_client_demo.py

Change QUESTION_DOCUMENT and QUESTION to a file in your documents folder and something it contains.
"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

QUESTION_DOCUMENT = "KNN.pdf"
QUESTION = "how is K chosen"


async def main():
    server = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Tools offered by the server:")
            for tool in tools.tools:
                print(f"  - {tool.name}: {tool.description.splitlines()[0]}")

            print("\n1) list_documents")
            result = await session.call_tool("list_documents", {})
            print(result.content[0].text)

            print(f"\n2) search_document({QUESTION_DOCUMENT!r}, {QUESTION!r})")
            result = await session.call_tool("search_document", {"name": QUESTION_DOCUMENT, "query": QUESTION})
            print(result.content[0].text[:800], "...")

            print(f"\n3) get_page({QUESTION_DOCUMENT!r}, 1)")
            result = await session.call_tool("get_page", {"name": QUESTION_DOCUMENT, "page": 1})
            print(result.content[0].text[:400], "...")


asyncio.run(main())
