"""Relative scoring of a group of trajectories, with no reward function.

Writing a reward function is the part of RL that does not scale: it is bespoke
per task, it needs tuning, and it silently rewards the wrong thing for weeks
before anyone notices.  The alternative is to never assign an absolute score at
all.  Show a judge several attempts at the *same* question and ask which ones
went better; rank them; hand the ranks to the optimiser.

This works because of a property of GRPO: it normalises rewards inside the
group before using them, so only the *ordering* survives.  Scores of 0.3, 0.5,
0.7 and of 30, 50, 70 produce identical updates.  A judge therefore does not
need a calibrated scale, which is the thing judges are worst at.

``RulerJudge`` ranks offline using the ground truth the scenario carries.
``LLMRulerJudge`` does the same job by showing transcripts to a model, which is
what you use when there is no ground truth -- the normal case.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence

from .scenarios import Scenario
from .tools import SQLToolset
from .trajectory import Trajectory


class RelativeJudge(Protocol):
    def score(
        self, scenario: Scenario, trajectories: Sequence[Trajectory]
    ) -> List[float]: ...


def ranks_to_scores(order: Sequence[int], size: int) -> List[float]:
    """Spread ranks evenly over [0, 1]; ``order`` is best-first indices."""
    if size <= 1:
        return [1.0] * size
    scores = [0.0] * size
    for position, index in enumerate(order):
        scores[index] = 1.0 - position / (size - 1)
    return scores


# Correctness tiers.  The gaps between them matter: efficiency must never be
# able to lift one tier above another, or the agent discovers that the cheapest
# way to avoid a bad answer is to give no answer at all.  That collapse is the
# most common way a hand-tuned reward quietly destroys an agent, and it is the
# reason the efficiency term below is bounded well under the smallest gap.
_ANSWERED_CORRECTLY = 1.0
_ANSWERED_WRONGLY = 0.4
_NO_ANSWER = 0.0
_MAX_EFFICIENCY_PENALTY = 0.3


@dataclass
class RulerJudge:
    """Offline relative judge.

    Stands in for an LLM reading the transcripts.  Its opinion is formed from
    the same things a judge would notice: did the run reach the right answer,
    did it waste turns, did it thrash on errors -- and in that order, with
    efficiency acting only as a tiebreaker.  These are combined only to produce
    an *ordering*; the combined number is thrown away, exactly as it would be
    with a model judge.
    """

    tools: Optional[SQLToolset] = None
    max_steps: int = 8

    def score(
        self, scenario: Scenario, trajectories: Sequence[Trajectory]
    ) -> List[float]:
        truth = scenario.answer(self.tools) if self.tools else None
        opinions = [self._opinion(t, truth) for t in trajectories]
        order = sorted(
            range(len(trajectories)), key=lambda i: opinions[i], reverse=True
        )
        return ranks_to_scores(order, len(trajectories))

    def _opinion(self, trajectory: Trajectory, truth: Optional[List[List[Any]]]) -> float:
        if trajectory.final_answer is None:
            correctness = _NO_ANSWER
        elif truth is None:
            correctness = (_ANSWERED_CORRECTLY + _ANSWERED_WRONGLY) / 2
        elif _same_rows(trajectory.final_answer, truth):
            correctness = _ANSWERED_CORRECTLY
        else:
            correctness = _ANSWERED_WRONGLY

        waste = (trajectory.turns + trajectory.errors) / (2 * self.max_steps)
        return correctness - _MAX_EFFICIENCY_PENALTY * min(waste, 1.0)


RULER_PROMPT = """\
Several attempts were made at the same task by an agent with database tools.
Rank them from best to worst. An attempt is better when it reaches a correct,
complete answer; when it wastes fewer turns; and when it recovers from errors
instead of repeating them. You do not have the correct answer -- judge the
reasoning and the evidence the transcript shows.

TASK: {question}

{transcripts}

Reply with JSON only: {{"ranking": [<attempt numbers, best first>]}}
"""


class LLMRulerJudge:
    """Relative judge backed by a model, for when there is no ground truth."""

    def __init__(
        self,
        model: str = "o4-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env

    def score(
        self, scenario: Scenario, trajectories: Sequence[Trajectory]
    ) -> List[float]:
        import json

        import httpx

        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set")
        transcripts = "\n\n".join(
            f"ATTEMPT {i + 1}:\n{t.render()}" for i, t in enumerate(trajectories)
        )
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": RULER_PROMPT.format(
                            question=scenario.question, transcripts=transcripts
                        ),
                    }
                ],
            },
            timeout=180.0,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        start, end = text.find("{"), text.rfind("}")
        if start < 0:
            # An unusable ranking must not become a confident training signal.
            return [0.5] * len(trajectories)
        ranking = json.loads(text[start : end + 1])["ranking"]
        order = [int(n) - 1 for n in ranking if 0 < int(n) <= len(trajectories)]
        seen = set(order)
        order += [i for i in range(len(trajectories)) if i not in seen]
        return ranks_to_scores(order, len(trajectories))


def _same_rows(a: Sequence[Sequence[Any]], b: Sequence[Sequence[Any]]) -> bool:
    """Row-order-insensitive comparison, tolerant of float formatting."""

    def normalise(rows):
        out = []
        for row in rows:
            out.append(
                tuple(
                    round(v, 6) if isinstance(v, float) else v for v in row
                )
            )
        return sorted(out, key=repr)

    return normalise(a) == normalise(b)
