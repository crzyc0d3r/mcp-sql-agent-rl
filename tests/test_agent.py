"""Tests for the tools, the schema-first incentive, RULER and GRPO."""

from __future__ import annotations

import random

import pytest

from agent.grpo import GRPOTrainer, group_advantages
from agent.policy import ACTIONS, AgentState, LinearPolicy, softmax
from agent.rollout import rollout
from agent.ruler import RulerJudge, ranks_to_scores, _same_rows
from agent.scenarios import Scenario, generate
from agent.tools import TOOL_NAMES, SQLToolset
from agent.trajectory import Step, Trajectory
from agent.writer import SchemaAwareWriter

pytestmark = pytest.mark.usefixtures("database")


@pytest.fixture(scope="session")
def database(tmp_path_factory):
    from db.build import build

    return build(tmp_path_factory.mktemp("db") / "company.db")


@pytest.fixture()
def tools(database):
    return SQLToolset(database)


# --- tools ------------------------------------------------------------------


def test_the_three_tools_are_advertised(tools):
    assert TOOL_NAMES == ("list_tables", "describe_table", "run_query")
    assert {s.name for s in tools.specs} == set(TOOL_NAMES)


def test_list_tables(tools):
    assert tools.call("list_tables").content == [
        "departments",
        "employees",
        "projects",
    ]


def test_describe_table_exposes_foreign_keys(tools):
    result = tools.call("describe_table", {"table": "projects"})
    references = {fk["references"] for fk in result.content["foreign_keys"]}
    assert references == {"employees.id", "departments.id"}


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE employees",
        "UPDATE employees SET salary = 0",
        "SELECT 1; DROP TABLE employees",
        "  delete from projects  ",
    ],
)
def test_writes_are_refused(tools, sql):
    result = tools.call("run_query", {"sql": sql})
    assert not result.ok
    assert tools.call("list_tables").content  # database still intact


def test_errors_are_returned_not_raised(tools):
    result = tools.call("run_query", {"sql": "SELECT * FROM nope"})
    assert not result.ok and "no such table" in result.error


def test_missing_argument_is_reported(tools):
    assert "missing argument" in tools.call("describe_table", {}).error


def test_unknown_tool_is_reported(tools):
    assert "unknown tool" in tools.call("teleport", {}).error


def test_injection_in_table_name_is_rejected(tools):
    assert not tools.call("describe_table", {"table": "employees; DROP TABLE x"}).ok


# --- scenarios --------------------------------------------------------------


def test_generated_scenarios_cover_several_difficulties(tools):
    scenarios = generate(tools.specs, count=8)
    assert len({s.difficulty for s in scenarios}) >= 3


def test_every_reference_query_runs_and_returns_rows(tools):
    for scenario in generate(tools.specs, count=99):
        assert scenario.answer(tools), scenario.question


def test_generation_requires_a_query_tool():
    from agent.tools import ToolSpec

    with pytest.raises(ValueError, match="run_query"):
        generate([ToolSpec("list_tables", "", {})])


# --- the schema-first incentive --------------------------------------------


def test_writer_needs_the_schema_before_it_writes_the_real_query(tools):
    scenario = next(s for s in generate(tools.specs, count=99) if s.difficulty == "join")
    writer = SchemaAwareWriter()
    blind = writer.write(scenario, described=[])
    informed = writer.write(scenario, described=list(scenario.tables))
    assert informed == scenario.reference_sql
    assert blind != scenario.reference_sql


def test_a_blind_query_never_produces_the_right_answer(tools):
    writer = SchemaAwareWriter()
    for scenario in generate(tools.specs, count=99):
        result = tools.call("run_query", {"sql": writer.write(scenario, [])})
        truth = scenario.answer(tools)
        assert not (result.ok and _same_rows(result.content["rows"], truth))


# --- rollout ----------------------------------------------------------------


def test_rollout_records_features_for_every_step(tools):
    scenario = generate(tools.specs, count=3)[0]
    trajectory = rollout(scenario, LinearPolicy(), tools, random.Random(1))
    assert trajectory.steps
    assert all(len(step.features) == 7 for step in trajectory.steps)
    assert all(step.action in ACTIONS for step in trajectory.steps)


def test_rollout_respects_the_step_budget(tools):
    scenario = generate(tools.specs, count=3)[0]
    trajectory = rollout(
        scenario, LinearPolicy(), tools, random.Random(2), max_steps=3
    )
    assert trajectory.turns <= 3


def test_explored_before_querying_diagnostic():
    trajectory = Trajectory("q")
    trajectory.steps = [
        Step("list_tables", {}, True, ""),
        Step("describe_table", {"table": "x"}, True, ""),
        Step("run_query", {"sql": "SELECT 1"}, True, ""),
    ]
    assert trajectory.explored_before_querying
    trajectory.steps = [Step("run_query", {"sql": "SELECT 1"}, True, "")]
    assert not trajectory.explored_before_querying


# --- RULER ------------------------------------------------------------------


def test_ranks_map_evenly_onto_zero_one():
    assert ranks_to_scores([2, 0, 1], 3) == [0.5, 0.0, 1.0]
    assert ranks_to_scores([0], 1) == [1.0]


def test_a_correct_answer_outranks_a_wrong_one_however_long(tools):
    scenario = generate(tools.specs, count=3)[0]
    truth = scenario.answer(tools)

    slow_and_right = Trajectory(scenario.question, final_answer=truth)
    slow_and_right.steps = [Step("run_query", {}, True, "")] * 8

    fast_and_wrong = Trajectory(scenario.question, final_answer=[["nonsense"]])
    fast_and_wrong.steps = [Step("run_query", {}, True, "")]

    scores = RulerJudge(tools=tools).score(scenario, [slow_and_right, fast_and_wrong])
    assert scores[0] > scores[1]


def test_giving_up_ranks_below_answering_wrongly(tools):
    """The collapse this ordering exists to prevent."""
    scenario = generate(tools.specs, count=3)[0]
    gave_up = Trajectory(scenario.question, final_answer=None)
    gave_up.steps = [Step("answer", {}, True, "")]
    wrong = Trajectory(scenario.question, final_answer=[["nope"]])
    wrong.steps = [Step("run_query", {}, True, "")] * 6
    scores = RulerJudge(tools=tools).score(scenario, [gave_up, wrong])
    assert scores[1] > scores[0]


def test_efficiency_breaks_ties_between_equally_correct_runs(tools):
    scenario = generate(tools.specs, count=3)[0]
    truth = scenario.answer(tools)
    short = Trajectory(scenario.question, final_answer=truth)
    short.steps = [Step("run_query", {}, True, "")] * 2
    long = Trajectory(scenario.question, final_answer=truth)
    long.steps = [Step("run_query", {}, True, "")] * 8
    scores = RulerJudge(tools=tools).score(scenario, [short, long])
    assert scores[0] > scores[1]


def test_row_comparison_ignores_order_and_float_noise():
    assert _same_rows([[1, 2.0000000001]], [[1, 2.0]])
    assert _same_rows([["a"], ["b"]], [["b"], ["a"]])
    assert not _same_rows([["a"]], [["a"], ["b"]])


# --- GRPO -------------------------------------------------------------------


def test_advantages_are_centred_and_scaled():
    advantages = group_advantages([0.0, 0.5, 1.0])
    assert abs(sum(advantages)) < 1e-9
    assert advantages[0] < 0 < advantages[2]


def test_a_group_that_all_scored_the_same_teaches_nothing():
    assert group_advantages([0.7] * 5) == [0.0] * 5


def test_only_the_ordering_matters_not_the_scale():
    assert group_advantages([0.3, 0.5, 0.7]) == pytest.approx(
        group_advantages([30.0, 50.0, 70.0])
    )


def test_softmax_sums_to_one():
    assert sum(softmax([3.0, -1.0, 0.5])) == pytest.approx(1.0)


def test_an_update_favours_the_above_average_trajectory():
    policy = LinearPolicy()
    features = AgentState(max_steps=8).features()
    good = Trajectory("q", reward=1.0)
    good.steps = [Step("list_tables", {}, True, "", 0.0, features)]
    bad = Trajectory("q", reward=0.0)
    bad.steps = [Step("answer", {}, True, "", 0.0, features)]

    before = policy.distribution(features)
    GRPOTrainer(policy, learning_rate=1.0, entropy_coef=0.0).step([[good, bad]])
    after = policy.distribution(features)

    assert after[ACTIONS.index("list_tables")] > before[ACTIONS.index("list_tables")]
    assert after[ACTIONS.index("answer")] < before[ACTIONS.index("answer")]
    assert good.advantage > 0 > bad.advantage


def test_entropy_bonus_flattens_a_committed_policy():
    features = AgentState(max_steps=8).features()
    policy = LinearPolicy(weights=[[4.0] + [0.0] * 6] + [[0.0] * 7 for _ in range(3)])
    trajectory = Trajectory("q", reward=0.5)
    trajectory.steps = [Step("list_tables", {}, True, "", 0.0, features)]

    peak_before = max(policy.distribution(features))
    GRPOTrainer(policy, learning_rate=1.0, entropy_coef=1.0).step([[trajectory]])
    assert max(policy.distribution(features)) < peak_before


def test_gradient_is_clipped():
    policy = LinearPolicy()
    features = AgentState(max_steps=8).features()
    trainer = GRPOTrainer(policy, learning_rate=0.0, max_grad_norm=0.001)
    good = Trajectory("q", reward=1.0)
    good.steps = [Step("list_tables", {}, True, "", 0.0, features)] * 50
    bad = Trajectory("q", reward=0.0)
    bad.steps = [Step("answer", {}, True, "", 0.0, features)]
    trainer.step([[good, bad]])  # must not raise or explode
    assert all(abs(v) < 1.0 for row in policy.weights for v in row)


# --- the loop actually learns ----------------------------------------------


@pytest.mark.slow
def test_training_raises_accuracy_and_schema_first_rate(tools):
    from train import evaluate

    scenarios = generate(tools.specs, count=8)
    policy = LinearPolicy()
    judge = RulerJudge(tools=tools)
    trainer = GRPOTrainer(policy, learning_rate=0.35, entropy_coef=0.04)
    rng = random.Random(0)

    before = evaluate(policy, scenarios, tools, random.Random(99))
    for step in range(400):
        trainer.entropy_coef = 0.04 * (1.0 - 0.9 * step / 399)
        groups = []
        for scenario in scenarios:
            group = [rollout(scenario, policy, tools, rng) for _ in range(6)]
            for trajectory, reward in zip(group, judge.score(scenario, group)):
                trajectory.reward = reward
            groups.append(group)
        trainer.step(groups)
    after = evaluate(policy, scenarios, tools, random.Random(99))

    assert after["accuracy"] > before["accuracy"] + 0.3
    assert after["schema_first"] > before["schema_first"]
