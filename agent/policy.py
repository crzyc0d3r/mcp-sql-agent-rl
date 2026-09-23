"""A tiny, trainable policy over tool choices.

The weights here stand in for an LLM's.  Using a linear softmax instead means
the full rollout-judge-update loop runs to convergence on a laptop CPU in a few
seconds, which is the only way to actually watch RL change an agent's behaviour
rather than read about it.  The update rule, the group-relative advantages and
the trajectory bookkeeping are the real thing; only the function approximator is
small.  ``train.py --help`` points at where a real backend plugs in.

State features are deliberately things an LLM would also have in context: what
has been called already, whether the last call failed, how many turns have gone
by.  The policy has to discover for itself that describing a table before
querying it pays off, because nothing in the features or the reward says so.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

ACTIONS: Tuple[str, ...] = ("list_tables", "describe_table", "run_query", "answer")

FEATURE_NAMES: Tuple[str, ...] = (
    "bias",
    "has_listed",
    "described_fraction",
    "has_queried",
    "last_failed",
    "step_fraction",
    "has_answer",
)


@dataclass
class AgentState:
    """Everything the policy is allowed to condition on."""

    has_listed: bool = False
    described: int = 0
    tables_known: int = 0
    has_queried: bool = False
    last_failed: bool = False
    step: int = 0
    max_steps: int = 8
    has_answer: bool = False

    def features(self) -> List[float]:
        described_fraction = (
            self.described / self.tables_known if self.tables_known else 0.0
        )
        return [
            1.0,
            1.0 if self.has_listed else 0.0,
            min(described_fraction, 1.0),
            1.0 if self.has_queried else 0.0,
            1.0 if self.last_failed else 0.0,
            self.step / self.max_steps,
            1.0 if self.has_answer else 0.0,
        ]


def softmax(logits: Sequence[float]) -> List[float]:
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


@dataclass
class LinearPolicy:
    """Softmax policy: ``p(action | features) = softmax(W . features)``."""

    weights: List[List[float]] = field(default_factory=list)
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = [[0.0] * len(FEATURE_NAMES) for _ in ACTIONS]

    def logits(self, features: Sequence[float]) -> List[float]:
        return [
            sum(w * f for w, f in zip(row, features)) / self.temperature
            for row in self.weights
        ]

    def distribution(self, features: Sequence[float]) -> List[float]:
        return softmax(self.logits(features))

    def sample(
        self, features: Sequence[float], rng: random.Random
    ) -> Tuple[int, float]:
        """Sample an action index and return it with its log-probability."""
        probabilities = self.distribution(features)
        roll = rng.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if roll <= cumulative:
                return index, math.log(max(probability, 1e-12))
        return len(probabilities) - 1, math.log(max(probabilities[-1], 1e-12))

    def greedy(self, features: Sequence[float]) -> int:
        probabilities = self.distribution(features)
        return max(range(len(probabilities)), key=probabilities.__getitem__)

    # -- gradient ---------------------------------------------------------
    def accumulate(
        self,
        gradient: List[List[float]],
        features: Sequence[float],
        action: int,
        weight: float,
    ) -> None:
        """Add ``weight * grad log p(action | features)`` into ``gradient``.

        For a softmax policy that gradient is ``(one_hot(action) - p) (x)
        features``, which is short enough to write out and check by hand.
        """
        probabilities = self.distribution(features)
        for a in range(len(ACTIONS)):
            coefficient = weight * ((1.0 if a == action else 0.0) - probabilities[a])
            if coefficient == 0.0:
                continue
            row = gradient[a]
            for i, f in enumerate(features):
                row[i] += coefficient * f

    def apply(self, gradient: List[List[float]], learning_rate: float) -> None:
        for row, grad_row in zip(self.weights, gradient):
            for i, g in enumerate(grad_row):
                row[i] += learning_rate * g

    def zero_gradient(self) -> List[List[float]]:
        return [[0.0] * len(FEATURE_NAMES) for _ in ACTIONS]

    # -- persistence ------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "actions": list(ACTIONS),
            "features": list(FEATURE_NAMES),
            "weights": self.weights,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "LinearPolicy":
        return cls(weights=[list(row) for row in data["weights"]])  # type: ignore[index]
