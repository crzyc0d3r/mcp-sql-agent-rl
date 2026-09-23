"""Training questions invented from the tool schemas, not hand-written.

Writing training data by hand is the bottleneck that stops most people from
trying RL on an agent: a few dozen questions is a day's work and still too few.
Since the tools advertise their own schemas, the schemas are enough to generate
a curriculum -- and because the database is reachable, each generated question
can be paired with a ground-truth answer computed by a reference query, so
correctness is checkable without anyone labelling anything.

``generate`` is deterministic and offline.  ``LLMScenarioGenerator`` does the
same job with a language model when you want more variety.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .tools import SQLToolset, ToolSpec


@dataclass(frozen=True)
class Scenario:
    """One training question, with the query that answers it."""

    question: str
    reference_sql: str
    difficulty: str  # "lookup" | "aggregate" | "join" | "edge"
    tables: Sequence[str] = ()

    def answer(self, tools: SQLToolset) -> Optional[List[List[Any]]]:
        """Ground truth, computed by running the reference query."""
        result = tools.call("run_query", {"sql": self.reference_sql})
        return result.content["rows"] if result.ok else None


# Single-table lookups, aggregates, multi-table joins, and edge cases where the
# naive query is wrong (an INNER JOIN silently drops the empty department; a
# project with a NULL lead disappears unless the join is LEFT).
_TEMPLATES: List[Scenario] = [
    Scenario(
        "Which departments are located in Berlin?",
        "SELECT name FROM departments WHERE location = 'Berlin' ORDER BY name",
        "lookup",
        ("departments",),
    ),
    Scenario(
        "How many employees are there in total?",
        "SELECT COUNT(*) FROM employees",
        "lookup",
        ("employees",),
    ),
    Scenario(
        "What is the highest salary in the company?",
        "SELECT MAX(salary) FROM employees",
        "aggregate",
        ("employees",),
    ),
    Scenario(
        "What is the average salary per department, for departments that have "
        "at least one employee?",
        "SELECT d.name, AVG(e.salary) FROM departments d "
        "JOIN employees e ON e.department_id = d.id GROUP BY d.id ORDER BY d.name",
        "join",
        ("departments", "employees"),
    ),
    Scenario(
        "Who leads the most expensive active project, and which department are "
        "they in?",
        "SELECT e.name, d.name FROM projects p "
        "JOIN employees e ON e.id = p.lead_id "
        "JOIN departments d ON d.id = p.department_id "
        "WHERE p.status = 'active' ORDER BY p.cost DESC LIMIT 1",
        "join",
        ("projects", "employees", "departments"),
    ),
    Scenario(
        "List every department together with its headcount, including "
        "departments with no employees.",
        "SELECT d.name, COUNT(e.id) FROM departments d "
        "LEFT JOIN employees e ON e.department_id = d.id GROUP BY d.id ORDER BY d.name",
        "edge",
        ("departments", "employees"),
    ),
    Scenario(
        "Which active projects have no assigned lead?",
        "SELECT name FROM projects WHERE lead_id IS NULL AND status = 'active'",
        "edge",
        ("projects",),
    ),
    Scenario(
        "Which department spends the most on active projects?",
        "SELECT d.name, SUM(p.cost) AS total FROM departments d "
        "JOIN projects p ON p.department_id = d.id WHERE p.status = 'active' "
        "GROUP BY d.id ORDER BY total DESC LIMIT 1",
        "join",
        ("departments", "projects"),
    ),
    Scenario(
        "What is the total budget across all departments?",
        "SELECT SUM(budget) FROM departments",
        "aggregate",
        ("departments",),
    ),
    Scenario(
        "Name the employees hired after 2022, with their department.",
        "SELECT e.name, d.name FROM employees e "
        "JOIN departments d ON d.id = e.department_id "
        "WHERE e.hired_on > '2022-12-31' ORDER BY e.name",
        "join",
        ("employees", "departments"),
    ),
]


def generate(
    specs: Sequence[ToolSpec] | None = None,
    count: int = 8,
    seed: int = 0,
) -> List[Scenario]:
    """Build a curriculum covering every difficulty band.

    ``specs`` is accepted so the caller can pass the schemas discovered from a
    live MCP server; the offline generator only checks that the tools it needs
    are present.
    """
    if specs is not None:
        available = {s.name for s in specs}
        if "run_query" not in available:
            raise ValueError("scenario generation needs a run_query tool")

    bands: Dict[str, List[Scenario]] = {}
    for scenario in _TEMPLATES:
        bands.setdefault(scenario.difficulty, []).append(scenario)

    rng = random.Random(seed)
    chosen: List[Scenario] = []
    # Round-robin over the bands so a small curriculum is never all lookups.
    order = sorted(bands)
    while len(chosen) < min(count, len(_TEMPLATES)):
        for band in order:
            pool = [s for s in bands[band] if s not in chosen]
            if pool and len(chosen) < count:
                chosen.append(rng.choice(pool))
    return chosen


SCENARIO_PROMPT = """\
You are writing training questions for an agent that can only call these tools:

{tools}

The database is a small company database. Write {count} natural questions a
person might ask it, ranging from single-table lookups to multi-table joins and
edge cases where the obvious query is subtly wrong. For each, give the SQL that
answers it correctly.

Reply with JSON only: a list of objects with keys "question", "reference_sql"
and "difficulty" (one of lookup, aggregate, join, edge).
"""


class LLMScenarioGenerator:
    """Generate scenarios with a model, from the tool schemas alone."""

    def __init__(
        self,
        model: str = "o4-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env

    def generate(self, specs: Sequence[ToolSpec], count: int = 8) -> List[Scenario]:
        import httpx

        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set")
        rendered = "\n".join(
            f"- {s.name}{tuple(s.parameters.get('properties', {}))}: {s.description}"
            for s in specs
        )
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": SCENARIO_PROMPT.format(
                            tools=rendered, count=count
                        ),
                    }
                ],
            },
            timeout=120.0,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end < 0:
            raise ValueError("generator did not return a JSON list")
        return [
            Scenario(
                question=item["question"],
                reference_sql=item["reference_sql"],
                difficulty=item.get("difficulty", "lookup"),
            )
            for item in json.loads(text[start : end + 1])
        ]
