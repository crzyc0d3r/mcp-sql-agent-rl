"""Turning a question into SQL.

Separated from the policy on purpose.  The policy decides *which tool to call
next*; the writer decides *what SQL to send* once the policy has chosen to
query.  In a real deployment both are the same language model, and swapping in
``LLMWriter`` makes them the same here too.

``SchemaAwareWriter`` is the offline stand-in.  It is not a text-to-SQL model:
it returns the scenario's reference query, but only once the agent has actually
inspected the tables that query touches.  Until then it produces the kind of
query a model writes when it is guessing at column names -- which fails, or
quietly returns the wrong rows.

That single rule is what makes the training signal real.  Nothing tells the
agent to call ``describe_table`` first; it is simply true that queries written
without the schema score badly, and GRPO finds the ordering that fixes it.
"""

from __future__ import annotations

import os
import re
from typing import Optional, Protocol, Sequence

from .scenarios import Scenario


class SQLWriter(Protocol):
    def write(self, scenario: Scenario, described: Sequence[str]) -> str: ...


class SchemaAwareWriter:
    """Correct SQL when the schema was inspected, a guess otherwise."""

    def write(self, scenario: Scenario, described: Sequence[str]) -> str:
        needed = set(scenario.tables)
        if needed and needed.issubset(set(described)):
            return scenario.reference_sql
        return self._guess(scenario)

    @staticmethod
    def _guess(scenario: Scenario) -> str:
        """A plausible query written without having read the schema.

        Two failure modes, both common in practice.  The usual one is a query
        that runs perfectly and answers the wrong question -- no error, no
        warning, just wrong rows.  The louder one is an invented column name,
        which the agent at least gets to see fail.
        """
        table = scenario.tables[0] if scenario.tables else "employees"
        if scenario.difficulty == "edge":
            # Guessing at a foreign-key name: a hard error, visible to the agent.
            other = scenario.tables[1] if len(scenario.tables) > 1 else "departments"
            return (
                f"SELECT * FROM {table} JOIN {other} "
                f"ON {table}.{_singular(other)}_name = {other}.name LIMIT 5"
            )
        return f"SELECT * FROM {table} LIMIT 5"


def _singular(table: str) -> str:
    return table[:-1] if table.endswith("s") else table


WRITER_PROMPT = """\
Write a single SQLite SELECT statement that answers the question.
Reply with the SQL only, no prose and no code fence.

Schemas you have inspected:
{schemas}

Question: {question}
"""


class LLMWriter:
    """Real text-to-SQL via any OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str = "qwen2.5-3b-instruct",
        base_url: str = "http://localhost:8000/v1",
        api_key_env: str = "OPENAI_API_KEY",
        schemas: Optional[dict] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.schemas = schemas or {}

    def write(self, scenario: Scenario, described: Sequence[str]) -> str:
        import httpx

        # Only the schemas the agent actually looked at are shown, so the
        # incentive to call describe_table survives the swap to a real model.
        rendered = (
            "\n".join(f"{t}: {self.schemas.get(t, 'not inspected')}" for t in described)
            or "(none inspected yet)"
        )
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ.get(self.api_key_env, '')}"},
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": WRITER_PROMPT.format(
                            schemas=rendered, question=scenario.question
                        ),
                    }
                ],
            },
            timeout=120.0,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        return re.sub(r"^```(?:sql)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
