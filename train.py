#!/usr/bin/env python3
"""Train the tool-calling agent end to end: rollout, rank, update, repeat.

    python db/build.py
    python train.py

Each training step, for every scenario, the agent runs `--group` times.  RULER
ranks those attempts against each other, GRPO turns the ranks into a gradient,
and the updated policy is used for the next batch.  Nothing in the reward
mentions ``describe_table``; the ordering "look at the schema, then query" is
something the loop has to find.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import List, Sequence

from agent.grpo import GRPOTrainer
from agent.policy import ACTIONS, FEATURE_NAMES, AgentState, LinearPolicy
from agent.rollout import rollout
from agent.ruler import LLMRulerJudge, RulerJudge
from agent.scenarios import Scenario, generate
from agent.tools import SQLToolset
from agent.trajectory import Trajectory

CHECKPOINTS = Path("checkpoints")


def evaluate(
    policy: LinearPolicy,
    scenarios: Sequence[Scenario],
    tools: SQLToolset,
    rng: random.Random,
    samples: int = 6,
) -> dict:
    """Measure behaviour, not reward: accuracy, turns, schema-first rate."""
    correct = turns = explored = total = 0
    for scenario in scenarios:
        truth = scenario.answer(tools)
        for _ in range(samples):
            trajectory = rollout(scenario, policy, tools, rng)
            total += 1
            turns += trajectory.turns
            explored += int(trajectory.explored_before_querying)
            if trajectory.final_answer is not None and truth is not None:
                from agent.ruler import _same_rows

                correct += int(_same_rows(trajectory.final_answer, truth))
    return {
        "accuracy": correct / total if total else 0.0,
        "avg_turns": turns / total if total else 0.0,
        "schema_first": explored / total if total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600, help="training steps")
    parser.add_argument("--group", type=int, default=6, help="rollouts per scenario")
    parser.add_argument("--scenarios", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.35)
    parser.add_argument(
        "--entropy",
        type=float,
        default=0.04,
        help="initial entropy bonus; annealed to a tenth by the final step",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="rank trajectories with a model instead of the offline judge "
        "(needs OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tools = SQLToolset()
    scenarios = generate(tools.specs, count=args.scenarios, seed=args.seed)
    policy = LinearPolicy()
    judge = LLMRulerJudge() if args.llm_judge else RulerJudge(tools=tools)
    trainer = GRPOTrainer(policy, learning_rate=args.lr, entropy_coef=args.entropy)

    before = evaluate(policy, scenarios, tools, random.Random(args.seed + 99))
    print(f"scenarios: {len(scenarios)}  group size: {args.group}")
    print(f"before training: {_fmt(before)}\n")

    history: List[dict] = []
    for step in range(1, args.steps + 1):
        # Anneal exploration: wide early so the deep behaviour is reachable,
        # narrow late so the policy can commit and stop wasting turns.
        progress = (step - 1) / max(args.steps - 1, 1)
        trainer.entropy_coef = args.entropy * (1.0 - 0.9 * progress)

        groups: List[List[Trajectory]] = []
        for scenario in scenarios:
            group = [
                rollout(scenario, policy, tools, rng) for _ in range(args.group)
            ]
            for trajectory, reward in zip(group, judge.score(scenario, group)):
                trajectory.reward = reward
            groups.append(group)

        norm = trainer.step(groups)
        flat = [t for group in groups for t in group]
        record = {
            "step": step,
            "grad_norm": round(norm, 5),
            "mean_turns": round(statistics.fmean(t.turns for t in flat), 2),
            "answered": round(
                sum(t.final_answer is not None for t in flat) / len(flat), 3
            ),
            "schema_first": round(
                sum(t.explored_before_querying for t in flat) / len(flat), 3
            ),
        }
        history.append(record)
        if step % max(args.steps // 10, 1) == 0 or step == 1:
            print(
                f"step {step:>4}  grad {record['grad_norm']:.4f}  "
                f"answered {record['answered']:.2f}  "
                f"schema-first {record['schema_first']:.2f}  "
                f"turns {record['mean_turns']:.2f}"
            )

    after = evaluate(policy, scenarios, tools, random.Random(args.seed + 99))
    print(f"\nafter training:  {_fmt(after)}")
    print(f"change:          accuracy {after['accuracy'] - before['accuracy']:+.1%}, "
          f"schema-first {after['schema_first'] - before['schema_first']:+.1%}, "
          f"turns {after['avg_turns'] - before['avg_turns']:+.2f}")

    print("\nlearned preferences at a fresh state (nothing called yet):")
    fresh = AgentState(max_steps=8).features()
    for action, probability in zip(ACTIONS, policy.distribution(fresh)):
        print(f"  {action:<15} {probability:.3f}")

    CHECKPOINTS.mkdir(exist_ok=True)
    checkpoint = CHECKPOINTS / "policy.json"
    checkpoint.write_text(
        json.dumps(
            {
                "policy": policy.to_dict(),
                "before": before,
                "after": after,
                "history": history,
                "feature_names": list(FEATURE_NAMES),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved {checkpoint}")


def _fmt(metrics: dict) -> str:
    return (
        f"accuracy {metrics['accuracy']:.1%}  "
        f"schema-first {metrics['schema_first']:.1%}  "
        f"avg turns {metrics['avg_turns']:.2f}"
    )


if __name__ == "__main__":
    main()
