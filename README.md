# mcp-sql-agent-rl

A complete reinforcement-learning loop for a tool-calling agent: an MCP server
over a real SQLite database, training questions generated from the tool schemas,
a relative judge that replaces the reward function, and GRPO turning rankings
into policy updates. It trains to convergence on a CPU in under a second.

## What it does and why

Supervised fine-tuning collects input-output pairs and teaches a model to
imitate them. That works when the task is "say the right thing". It works badly
when the task is "search the schema, notice the foreign key, write the JOIN,
recover when the column name was wrong" — because what you want the agent to
learn is *how to succeed*, and nobody can write down the correct trajectory for
every question in advance.

So instead: let the agent try, score the attempts against each other, and
reinforce whatever went better. Three pieces make that practical.

**GRPO** replaces the critic with the group. Run the same question `N` times,
compute each attempt's advantage relative to the group mean, push the policy
toward the above-average runs. No value network to train alongside the policy.

**RULER** replaces the reward function. Hand-engineering rewards is the chore
that stops most people from trying RL on an agent at all — it is bespoke per
task, needs tuning, and silently rewards the wrong thing for weeks. A relative
judge sidesteps it: show a judge several attempts at the same question, ask
which went better, use the ranking. This works precisely *because* GRPO
normalises rewards within the group — scores of `0.3, 0.5, 0.7` and of
`30, 50, 70` produce identical updates, so the judge never needs a calibrated
scale, which is the thing judges are worst at.

**Scenario generation from tool schemas** replaces the training set. The tools
advertise their own schemas, so the schemas are enough to invent a curriculum,
and because the database is reachable each question can be paired with a
ground-truth answer computed from a reference query. No labelling.

### The behaviour it learns

Nothing in the reward mentions `describe_table`. What is true is only that a
query written without the schema does not return the right rows. The agent has
to find the ordering itself. It does:

```
                      accuracy   schema-first   avg turns
before training           6.2 %        39.6 %        3.65
after 600 steps          87.5 %        91.7 %        7.79

action preference at a fresh state, after training:
  list_tables     0.909
  describe_table  0.046
  run_query       0.037
  answer          0.007
```

"schema-first" is the share of runs that inspect a table before their first
query — a diagnostic only, never fed back as reward. It goes from a coin flip
to near-certain, and accuracy follows it.

Watch the training log and you can see the ladder being climbed. The first
behaviour worth anything is "always run a query" (a wrong answer beats no
answer). Only later does the longer sequence — list, describe, *then* query —
get sampled often enough to be reinforced. Holding the policy open long enough
for that second rung to be reachable is what the entropy bonus is for.

## Architecture

```mermaid
flowchart TD
    subgraph Backend["Environment"]
      DB[("company.db<br/>departments / employees / projects")]
      T["agent/tools.py<br/>list_tables · describe_table · run_query"]
      S["mcp_server.py<br/>FastMCP, port 8000"]
      DB --- T
      T --- S
    end

    T -->|"tool schemas"| G["agent/scenarios.py<br/>generate curriculum<br/>+ reference SQL"]
    G -->|"scenario"| R

    subgraph Loop["Training step"]
      R["agent/rollout.py<br/>run the agent N times"]
      R -->|"tool calls"| T
      T -->|"rows / errors"| R
      R --> W["agent/writer.py<br/>SQL only as good as<br/>the schema seen so far"]
      W --> R
      R -->|"N Trajectories"| J["agent/ruler.py<br/>rank best to worst"]
      J -->|"scores in 0..1"| A["agent/grpo.py<br/>A = (r - mean) / std"]
      A -->|"gradient + entropy bonus"| P["agent/policy.py<br/>LinearPolicy weights"]
      P -->|"improved policy"| R
    end

    G -.->|"ground truth<br/>(offline judge only)"| J
    P --> C["checkpoints/policy.json"]
    R -.-> M["accuracy · schema-first · turns"]
```

## Code map

| File | Responsibility |
|---|---|
| `db/schema.sql`, `db/build.py` | The environment: three tables, two foreign keys, a department with no employees and a project with no lead — so the obvious `INNER JOIN` is quietly wrong. `build.py` is idempotent, so every run starts from identical data. |
| `agent/tools.py` | The three tools, plus their schemas as first-class `ToolSpec` objects. `SQLToolset` is the in-process implementation used by training (read-only connection, SELECT-only guard, errors returned rather than raised so the agent can recover). `MCPToolset` calls the same tools over a live MCP server and can discover schemas from it. |
| `mcp_server.py` | FastMCP wrapper around `SQLToolset`. One implementation of each tool, exposed over the real protocol on port 8000. |
| `agent/scenarios.py` | `Scenario` = question + reference SQL + difficulty band. `generate` builds a curriculum from the tool schemas, round-robin across bands so a small curriculum is never all lookups. `LLMScenarioGenerator` does the same with a model when you want more variety. |
| `agent/policy.py` | `AgentState` (what the policy may condition on: what has been called, whether the last call failed, how far through the budget) and `LinearPolicy`, a softmax over four actions with hand-written `grad log p` and a checkpoint format. |
| `agent/writer.py` | Turns a question into SQL, separately from the decision of *which tool to call*. `SchemaAwareWriter` returns the correct query only once the tables it touches have been described, and otherwise writes what a model guessing at column names writes. `LLMWriter` swaps in a real text-to-SQL model, showing it only the schemas the agent actually inspected. |
| `agent/rollout.py` | One episode: sample an action, call the tool, update state, record the step with the log-probability the policy assigned it. An ordinary agent loop, instrumented for the gradient. |
| `agent/trajectory.py` | `Step` and `Trajectory` — the run history, plus the `explored_before_querying` diagnostic and the compact transcript a judge is shown. |
| `agent/ruler.py` | Relative scoring. `RulerJudge` ranks offline using ground truth; `LLMRulerJudge` ranks by showing transcripts to a model. Both emit ranks mapped onto `[0, 1]`, never a calibrated score. The correctness tiers and the bounded efficiency penalty are load-bearing — see below. |
| `agent/grpo.py` | `group_advantages` (centre and scale within the group; a group that all scored alike contributes nothing) and `GRPOTrainer`, with gradient clipping and an entropy bonus. |
| `train.py` | The loop, plus `evaluate` — which measures behaviour (accuracy, average turns, schema-first rate), not reward. Saves a checkpoint with the full history. |
| `tests/test_agent.py` | Tool safety (write statements, injection in a table name, missing arguments), reference queries all returning rows, the schema-first incentive actually biting, RULER's ordering guarantees, GRPO's scale-invariance and clipping, and a `slow`-marked test that the loop really does raise accuracy. |

### Two design decisions worth reading before you change anything

**The correctness tiers in `ruler.py` are not arbitrary.** Answering correctly
ranks above answering wrongly, which ranks above not answering at all, and the
efficiency penalty is bounded well below the smallest gap between tiers. Remove
that bound and the agent discovers within fifty steps that the cheapest way to
avoid a bad answer is to produce no answer — it learns to give up immediately,
and every metric except "turns" gets worse. There is a test named for this.

**The entropy bonus is what makes the deep behaviour reachable.** Without it
the policy commits to the first behaviour that pays (always query) and never
samples the five-step sequence that would pay more. It is annealed to a tenth
of its initial value over training so the policy can still commit at the end.
Real GRPO implementations reach for a KL term against a reference policy for
the same reason.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
python db/build.py     # creates db/company.db
python train.py        # ~1 second, no GPU, no API key
pytest -q              # add -m "not slow" to skip the full training test
```

`train.py` prints the before/after comparison, the learned action preferences,
and writes `checkpoints/policy.json`.

```
python train.py --steps 600 --group 6 --lr 0.35 --entropy 0.04
```

| flag | default | meaning |
|---|---|---|
| `--steps` | 600 | training steps |
| `--group` | 6 | rollouts per scenario per step (the GRPO group) |
| `--scenarios` | 8 | curriculum size |
| `--entropy` | 0.04 | initial entropy bonus, annealed over training |
| `--llm-judge` | off | rank with a model instead of the offline judge |

Only `db/build.py`, `train.py` and the tests are needed for the core loop, and
they use the standard library alone. `requirements.txt` covers the optional
pieces.

### Running the MCP server

```bash
pip install fastmcp
python mcp_server.py          # http://127.0.0.1:8000/mcp
```

Then point any MCP client at it, or use `MCPToolset` to drive the same three
tools over the protocol and discover their schemas from the server rather than
assuming them.

### Using a real judge

```bash
export OPENAI_API_KEY=...
python train.py --llm-judge
```

`LLMRulerJudge` shows the judge the transcripts with no ground truth attached
and asks only for a ranking — the normal case, where you have no labels. An
unparseable ranking degrades to a flat score rather than becoming a confident
wrong signal.

## Honest limits

- **The policy is a linear softmax, not a language model.** That is the point:
  it makes the whole loop run to convergence in under a second so the learning
  is something you watch rather than read about. The update rule, the
  group-relative advantages and the trajectory bookkeeping are the real thing;
  only the function approximator is small. For the real version — vLLM
  inference, a GRPO trainer, LoRA checkpoints hot-loaded between rollout
  batches — see [OpenPipe/ART](https://github.com/OpenPipe/ART), whose client
  and backend split this repository mirrors.
- **`SchemaAwareWriter` is a stand-in, not a text-to-SQL model.** It encodes one
  rule: queries written without the schema are wrong. That rule is what makes
  the training signal real, and `LLMWriter` replaces it with an actual model
  under the same incentive.
- **The agent does not learn to stop early.** Accuracy and schema-first rate
  improve sharply; average turns rise to the step budget. The `answer` action
  only ever appeared in early, answer-less trajectories, so it was suppressed
  before it could become useful — a credit-assignment problem, since every step
  in a run shares that run's single end-of-episode advantage. Per-step credit,
  or a KL term against a reference policy, is the standard fix and is left as
  an exercise.
- **The database is tiny and the curriculum is ten questions.** Enough to show
  the loop working; not a benchmark.

## Related work

- [OpenPipe/ART](https://github.com/OpenPipe/ART) — the open-source framework
  for GRPO-based RL on real agents, including RULER.
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning](https://arxiv.org/abs/2402.03300)
  — the paper GRPO comes from.
- [Model Context Protocol](https://modelcontextprotocol.io) and
  [FastMCP](https://github.com/jlowin/fastmcp) — the tool-serving layer.
