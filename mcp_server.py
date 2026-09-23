#!/usr/bin/env python3
"""FastMCP server exposing the three database tools.

Built locally rather than pointed at a hosted MCP service, so the whole loop --
server, agent, judge, trainer -- runs on one machine with no account anywhere.

    python db/build.py
    python mcp_server.py          # serves http://127.0.0.1:8000/mcp

The handlers delegate to ``SQLToolset``, which is also what training calls
directly.  There is exactly one implementation of each tool.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from fastmcp import FastMCP

from agent.tools import SQLToolset

mcp = FastMCP("company-db")
_tools = SQLToolset()


def _unwrap(name: str, arguments: Dict[str, Any]) -> Any:
    result = _tools.call(name, arguments)
    if not result.ok:
        raise ValueError(result.error)
    return result.content


@mcp.tool
def list_tables() -> List[str]:
    """List every table in the company database."""
    return _unwrap("list_tables", {})


@mcp.tool
def describe_table(table: str) -> Dict[str, Any]:
    """Show the columns, types and foreign keys of one table.

    Call this before writing a query against a table you have not inspected.
    """
    return _unwrap("describe_table", {"table": table})


@mcp.tool
def run_query(sql: str) -> Dict[str, Any]:
    """Run a read-only SELECT against the company database and return the rows."""
    return _unwrap("run_query", {"sql": sql})


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=os.environ.get("MCP_HOST", "127.0.0.1"),
        port=int(os.environ.get("MCP_PORT", "8000")),
    )
