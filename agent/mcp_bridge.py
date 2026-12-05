"""Expose an MCP server's tools as LangChain tools, using the MCP 2.x client directly.

(langchain-mcp-adapters only supports the 1.x SDK at the time of writing, so this is the small bridge we need.)
"""
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import Client, StdioServerParameters


def server_params() -> StdioServerParameters:
    """Launch the commerce-ops MCP server as a subprocess over stdio, like Claude Desktop would."""
    return StdioServerParameters(
        command=sys.executable, args=["-m", "ops_mcp.server"],
        env={**os.environ, "STORE_DSN": os.environ.get("STORE_DSN", "postgresql://ops:ops@localhost:5432/store")},
    )


def result_text(result) -> tuple[str, bool]:
    """Turn an MCP CallToolResult into (text for the model, is_error)."""
    if result.is_error:
        msg = " ".join(getattr(c, "text", "") for c in result.content).strip()
        return msg.replace("Error executing tool ", "", 1), True
    if result.structured_content is not None:
        return json.dumps(result.structured_content, default=str), False
    return " ".join(getattr(c, "text", "") for c in result.content), False


def to_langchain(client: Client, tool) -> StructuredTool:
    async def call(**kwargs: Any) -> str:
        text, is_error = result_text(await client.call_tool(tool.name, kwargs))
        return f"ERROR: {text}" if is_error else text

    return StructuredTool.from_function(
        coroutine=call, name=tool.name, description=tool.description or tool.name,
        args_schema=tool.input_schema,  # the MCP tool's JSON schema, passed straight to the model
    )


@asynccontextmanager
async def mcp_tools(target=None):
    """Connect to the MCP server and yield (client, {name: LangChain tool}).

    `target` may be an MCPServer instance (in-process, used in tests) or StdioServerParameters.
    """
    async with Client(target if target is not None else server_params()) as client:
        listed = (await client.list_tools()).tools
        yield client, {t.name: to_langchain(client, t) for t in listed}
