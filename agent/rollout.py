"""One episode: a question in, a Trajectory out.

This is an ordinary agent loop -- pick a tool, call it, read the result, decide
again.  The only difference from a normal agent is that every decision is
recorded with the log-probability the policy gave it, because that is what the
gradient needs later.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

from .policy import ACTIONS, AgentState, LinearPolicy
from .scenarios import Scenario
from .tools import SQLToolset
from .trajectory import Step, Trajectory
from .writer import SchemaAwareWriter, SQLWriter

MAX_STEPS = 8


def rollout(
    scenario: Scenario,
    policy: LinearPolicy,
    tools: SQLToolset,
    rng: random.Random,
    writer: Optional[SQLWriter] = None,
    max_steps: int = MAX_STEPS,
    greedy: bool = False,
) -> Trajectory:
    """Run the agent once against one question."""
    writer = writer or SchemaAwareWriter()
    trajectory = Trajectory(question=scenario.question)
    state = AgentState(max_steps=max_steps)
    known_tables: List[str] = []
    described: List[str] = []

    for step_index in range(max_steps):
        state.step = step_index
        features = state.features()
        if greedy:
            action_index, logprob = policy.greedy(features), 0.0
        else:
            action_index, logprob = policy.sample(features, rng)
        action = ACTIONS[action_index]

        if action == "answer":
            trajectory.steps.append(
                Step(action, {}, True, "stopped", logprob, features)
            )
            break

        arguments, result = _execute(
            action, scenario, tools, writer, known_tables, described, rng
        )
        trajectory.steps.append(
            Step(action, arguments, result.ok, result.render(), logprob, features)
        )

        # Update the state the next decision is conditioned on.
        state.last_failed = not result.ok
        if action == "list_tables" and result.ok:
            known_tables = list(result.content)
            state.has_listed = True
            state.tables_known = len(known_tables)
        elif action == "describe_table" and result.ok:
            table = arguments.get("table")
            if table and table not in described:
                described.append(table)
            state.described = len(described)
        elif action == "run_query":
            state.has_queried = True
            if result.ok:
                trajectory.final_sql = arguments.get("sql")
                trajectory.final_answer = result.content["rows"]
                state.has_answer = True

    return trajectory


def _execute(
    action: str,
    scenario: Scenario,
    tools: SQLToolset,
    writer: SQLWriter,
    known_tables: Sequence[str],
    described: Sequence[str],
    rng: random.Random,
):
    """Fill in the arguments the policy does not choose, then call the tool."""
    if action == "list_tables":
        return {}, tools.call("list_tables")

    if action == "describe_table":
        # Prefer a table the question mentions and that has not been described
        # yet; otherwise fall back to anything unexplored. Calling
        # describe_table before list_tables means guessing at a name, and the
        # tool says so.
        candidates = [t for t in known_tables if t not in described]
        wanted = [t for t in candidates if t.lower() in scenario.question.lower()]
        if wanted:
            table = wanted[0]
        elif candidates:
            table = rng.choice(candidates)
        elif known_tables:
            table = rng.choice(list(known_tables))
        else:
            table = "unknown_table"
        return {"table": table}, tools.call("describe_table", {"table": table})

    sql = writer.write(scenario, described)
    return {"sql": sql}, tools.call("run_query", {"sql": sql})
