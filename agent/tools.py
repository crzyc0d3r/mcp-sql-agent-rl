"""The three database tools, and the two ways the agent can reach them.

The tools themselves are plain Python so the training loop can call them
millions of times without a socket in the way.  ``mcp_server.py`` wraps exactly
these functions in a FastMCP server, and ``MCPToolset`` speaks to that server
over the real protocol -- so what you train against and what you deploy against
are the same three tools.

Tool *schemas* are first-class here rather than an afterthought.  Scenario
generation reads them to invent training questions, and the policy features are
derived from them, so a fourth tool added to ``TOOL_SPECS`` flows through the
whole pipeline without any other edit.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_DB = Path(__file__).resolve().parent.parent / "db" / "company.db"

MAX_ROWS = 50

# Only read paths are exposed.  The agent is being trained by trial and error;
# giving it a way to modify the database would mean training against a moving
# target, quite apart from the obvious.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolSpec:
    """A tool's public contract, in the shape MCP advertises it."""

    name: str
    description: str
    parameters: Dict[str, Any]

    @property
    def required(self) -> List[str]:
        return list(self.parameters.get("required", []))


TOOL_SPECS: Sequence[ToolSpec] = (
    ToolSpec(
        name="list_tables",
        description="List every table in the company database.",
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    ToolSpec(
        name="describe_table",
        description=(
            "Show the columns, types and foreign keys of one table. Call this "
            "before writing a query against a table you have not inspected."
        ),
        parameters={
            "type": "object",
            "properties": {
                "table": {"type": "string", "description": "Name of the table."}
            },
            "required": ["table"],
        },
    ),
    ToolSpec(
        name="run_query",
        description=(
            "Run a read-only SELECT against the company database and return the "
            "rows. Only SELECT is permitted."
        ),
        parameters={
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single SELECT statement."}
            },
            "required": ["sql"],
        },
    ),
)

TOOL_NAMES = tuple(spec.name for spec in TOOL_SPECS)


@dataclass
class ToolResult:
    ok: bool
    content: Any
    error: Optional[str] = None

    def render(self, limit: int = 600) -> str:
        text = str(self.error) if not self.ok else str(self.content)
        return text[:limit]


class SQLToolset:
    """In-process implementation of the three tools."""

    def __init__(self, db_path: Path | str = DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"{self.db_path} not found -- run `python db/build.py` first"
            )
        self.calls: List[str] = []

    # -- schemas ----------------------------------------------------------
    @property
    def specs(self) -> Sequence[ToolSpec]:
        return TOOL_SPECS

    # -- dispatch ---------------------------------------------------------
    def call(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> ToolResult:
        arguments = arguments or {}
        self.calls.append(name)
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolResult(False, None, f"unknown tool: {name}")
        spec = next((s for s in TOOL_SPECS if s.name == name), None)
        missing = [key for key in (spec.required if spec else []) if key not in arguments]
        if missing:
            return ToolResult(False, None, f"missing argument(s): {', '.join(missing)}")
        try:
            return handler(**arguments)
        except TypeError as exc:
            return ToolResult(False, None, f"bad arguments: {exc}")
        except sqlite3.Error as exc:
            # Errors are returned, not raised: recovering from a bad query is
            # one of the behaviours the agent is supposed to learn.
            return ToolResult(False, None, f"sqlite error: {exc}")

    # -- tools ------------------------------------------------------------
    def _tool_list_tables(self) -> ToolResult:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return ToolResult(True, [r[0] for r in rows])

    def _tool_describe_table(self, table: str) -> ToolResult:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table or ""):
            return ToolResult(False, None, f"invalid table name: {table!r}")
        with self._connect() as connection:
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            if not columns:
                return ToolResult(False, None, f"no such table: {table}")
            keys = connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        return ToolResult(
            True,
            {
                "table": table,
                "columns": [
                    {"name": c[1], "type": c[2], "not_null": bool(c[3]), "pk": bool(c[5])}
                    for c in columns
                ],
                "foreign_keys": [
                    {"column": k[3], "references": f"{k[2]}.{k[4]}"} for k in keys
                ],
            },
        )

    def _tool_run_query(self, sql: str) -> ToolResult:
        stripped = (sql or "").strip().rstrip(";").strip()
        if not stripped:
            return ToolResult(False, None, "empty query")
        if ";" in stripped:
            return ToolResult(False, None, "only one statement per call")
        if not re.match(r"^(select|with)\b", stripped, re.IGNORECASE):
            return ToolResult(False, None, "only SELECT queries are permitted")
        if _FORBIDDEN.search(stripped):
            return ToolResult(False, None, "only SELECT queries are permitted")
        with self._connect() as connection:
            cursor = connection.execute(stripped)
            rows = cursor.fetchmany(MAX_ROWS)
            columns = [d[0] for d in cursor.description or []]
        return ToolResult(True, {"columns": columns, "rows": [list(r) for r in rows]})

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection


class MCPToolset:
    """Adapter that calls the same tools over a live MCP server.

    Used by ``--mcp``.  Training normally runs against ``SQLToolset`` for speed;
    this exists so the agent can be exercised over the real protocol, and so
    that ``TOOL_SPECS`` can be replaced by whatever the server advertises.
    """

    def __init__(self, url: str = "http://127.0.0.1:8000/mcp") -> None:
        from fastmcp import Client  # optional dependency

        self._client = Client(url)
        self.calls: List[str] = []
        self._specs: List[ToolSpec] = []

    async def discover(self) -> Sequence[ToolSpec]:
        """Read the tool schemas off the server rather than assuming them."""
        async with self._client as client:
            tools = await client.list_tools()
        self._specs = [
            ToolSpec(t.name, t.description or "", t.inputSchema or {}) for t in tools
        ]
        return self._specs

    @property
    def specs(self) -> Sequence[ToolSpec]:
        return self._specs or TOOL_SPECS

    async def acall(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> ToolResult:
        self.calls.append(name)
        try:
            async with self._client as client:
                result = await client.call_tool(name, arguments or {})
        except Exception as exc:  # transport or server-side failure
            return ToolResult(False, None, f"{type(exc).__name__}: {exc}")
        return ToolResult(True, getattr(result, "data", result))
