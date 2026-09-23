"""Group Relative Policy Optimization, in the small.

The idea in three lines: sample a group of attempts at the same task, work out
how each one did *relative to the group average*, then push the policy toward
the above-average ones and away from the rest.  No value network, no critic to
train alongside the policy -- the group is the baseline.

    A_i = (r_i - mean(r)) / std(r)
    grad = sum_i A_i * sum_t grad log p(a_t | s_t)

Normalising by the group's own spread is what makes the absolute scale of the
rewards irrelevant, and therefore what makes a relative judge like RULER usable
as a reward source at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

from .policy import ACTIONS, LinearPolicy
from .trajectory import Trajectory

EPSILON = 1e-8


def group_advantages(rewards: Sequence[float]) -> List[float]:
    """Centre and scale rewards within one group."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std < EPSILON:
        # Every attempt scored the same: the group says nothing, so it
        # contributes nothing rather than amplifying rounding noise.
        return [0.0] * len(rewards)
    return [(r - mean) / std for r in rewards]


@dataclass
class GRPOTrainer:
    """One GRPO update per call to :meth:`step`.

    ``entropy_coef`` is the difference between an agent that keeps learning and
    one that stops.  The first behaviour worth any reward at all is usually a
    shallow one -- here, "always run a query" -- and a policy that commits to it
    never samples the longer sequence that would score higher.  A small entropy
    bonus holds the distribution open long enough for the deeper behaviour to
    be discovered.  Real GRPO implementations reach for a KL term against a
    reference policy for the same reason.
    """

    policy: LinearPolicy
    learning_rate: float = 0.35
    max_grad_norm: float = 5.0
    entropy_coef: float = 0.04

    def step(self, groups: Sequence[Sequence[Trajectory]]) -> float:
        """One update over one or more groups. Returns the gradient norm."""
        gradient = self.policy.zero_gradient()
        counted = 0

        for group in groups:
            advantages = group_advantages([t.reward for t in group])
            for trajectory, advantage in zip(group, advantages):
                trajectory.advantage = advantage
                if advantage == 0.0:
                    continue
                # Every decision in a run shares that run's advantage: with a
                # single reward at the end there is nothing finer-grained to
                # attribute credit with.
                for step in trajectory.steps:
                    try:
                        action_index = ACTIONS.index(step.action)
                    except ValueError:
                        continue
                    self.policy.accumulate(
                        gradient, step.features, action_index, advantage
                    )
                    counted += 1

        if counted:
            for row in gradient:
                for i in range(len(row)):
                    row[i] /= counted

        if self.entropy_coef:
            self._add_entropy_gradient(groups, gradient)

        norm = math.sqrt(sum(v * v for row in gradient for v in row))
        if norm > self.max_grad_norm and norm > 0:
            scale = self.max_grad_norm / norm
            for row in gradient:
                for i in range(len(row)):
                    row[i] *= scale

        self.policy.apply(gradient, self.learning_rate)
        return norm

    def _add_entropy_gradient(
        self, groups: Sequence[Sequence[Trajectory]], gradient: List[List[float]]
    ) -> None:
        """Push every visited state back toward a flatter action distribution.

        ``d H / d logit_a = -p_a (log p_a + H)``, ascended rather than descended
        because entropy is a bonus.
        """
        states = [
            step.features
            for group in groups
            for trajectory in group
            for step in trajectory.steps
        ]
        if not states:
            return
        scale = self.entropy_coef / len(states)
        for features in states:
            probabilities = self.policy.distribution(features)
            entropy = -sum(p * math.log(max(p, EPSILON)) for p in probabilities)
            for a, p in enumerate(probabilities):
                coefficient = -scale * p * (math.log(max(p, EPSILON)) + entropy)
                if coefficient == 0.0:
                    continue
                row = gradient[a]
                for i, f in enumerate(features):
                    row[i] += coefficient * f
