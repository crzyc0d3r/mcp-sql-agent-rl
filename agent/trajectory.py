"""The record of one agent run -- the object RL actually learns from."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class Step:
    """One decision and what came back."""

    action: str
    arguments: Dict[str, Any]
    ok: bool
    observation: str
    # Log-probability the policy assigned to this action, needed for the
    # gradient; and the state features it was conditioned on.
    logprob: float = 0.0
    features: Sequence[float] = ()


@dataclass
class Trajectory:
    """The complete history of one attempt at one question."""

    question: str
    steps: List[Step] = field(default_factory=list)
    final_answer: Optional[List[List[Any]]] = None
    final_sql: Optional[str] = None
    reward: float = 0.0
    advantage: float = 0.0

    @property
    def turns(self) -> int:
        return len(self.steps)

    @property
    def errors(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    @property
    def tool_sequence(self) -> List[str]:
        return [s.action for s in self.steps]

    @property
    def explored_before_querying(self) -> bool:
        """Did it look at a schema before its first query?

        This is the behaviour the loop is supposed to discover on its own, so
        it is tracked as a diagnostic and never fed back as a reward.
        """
        for step in self.steps:
            if step.action == "run_query":
                return False
            if step.action == "describe_table":
                return True
        return False

    def render(self, limit: int = 200) -> str:
        """Compact transcript -- what a judge is shown."""
        lines = [f"Q: {self.question}"]
        for index, step in enumerate(self.steps, start=1):
            args = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
            status = "ok" if step.ok else "ERROR"
            lines.append(
                f"{index}. {step.action}({args}) -> [{status}] "
                f"{step.observation[:limit]}"
            )
        lines.append(f"Final answer: {self.final_answer}")
        return "\n".join(lines)
