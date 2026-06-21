# Adaptive Agent

A task-execution agent that does three things most agent frameworks don't:

1. **Targeted plan repair**, not replan-from-scratch. When a step fails, only
   that step and its downstream dependents are redone — sibling branches and
   everything upstream stay untouched.
2. **Verifiable tool use.** Every tool call is wrapped in a Design-by-Contract
   precondition/postcondition check, so silently-wrong tool outputs (empty
   search results, miscalculated numbers, failed writes) are caught instead
   of silently propagating.
3. **Cost-aware model routing.** Each step is routed to a cheap or expensive
   model tier based on an estimated difficulty score, a budget cap, and
   automatic escalation after a cheap-tier failure — instead of hardcoding
   one model for the whole agent.

This isn't three separate ideas bolted together for effect — they interact:
the contract layer is what *detects* the failures that trigger repair, and
the router decides what tier handles the *retry*. Full architecture below.

## Why this exists

Most public agent repos demo a single happy-path run. This one ships with an
**evaluation harness that proves the design choices matter**, with real
numbers comparing this approach against the naive baselines:

```
=== Linear graph (research -> calc -> write -> email) ===
strategy         routing          success  avg_cost   avg_lat_ms repairs  replans
targeted_repair  cost_aware         82.5%  $0.0629       4605    1.10    0.00
naive_replan     cost_aware         80.0%  $0.1364       9759    0.00    2.12

  -> targeted_repair vs naive_replan: -53.9% cost, -52.8% latency, comparable success rate

=== Wide graph (5 independent branches -> aggregate -> write -> email) ===
strategy         routing          success  avg_cost   avg_lat_ms repairs  replans
targeted_repair  cost_aware         75.0%  $0.1079       7796    2.08    0.00
naive_replan     cost_aware         52.5%  $0.3154      22179    0.00    4.50

  -> targeted_repair vs naive_replan: -65.8% cost, -64.8% latency, +22.5pp success rate
```

The wide-graph result is the interesting one: when a graph has independent
parallel work (which most real agent tasks do — multiple searches, multiple
sub-analyses), a naive "replan from scratch on failure" agent throws away
validated work from sibling branches every time anything fails. That cost
compounds. Targeted repair doesn't pay it.

Reproduce these numbers yourself:
```bash
python -m eval.run_eval
```

## Architecture

```
                    ┌─────────────────┐
   TaskGraph  ───►   │  AgentExecutor   │
   (DAG of steps)     │                  │
                    │  1. CostAwareRouter.decide(node)
                    │       -> tier (cheap/expensive)
                    │  2. LLM.complete(prompt, tier)
                    │  3. ToolContract.precondition(args)
                    │  4. tool_fn(args)
                    │  5. ToolContract.postcondition(args, result)
                    │       -> on violation: targeted repair
                    │          (reset failed node + descendants only)
                    │          or naive replan (reset everything)
                    └────────┬─────────┘
                             │
                    TraceEvent log (full observability:
                    routing decisions, contract violations,
                    repair scope, cost/latency per node)
```

Key files:
- `agent/models.py` — TaskNode, ToolContract, TraceEvent (the shared vocabulary)
- `agent/executor.py` — the executor: topological run, contract checks, repair logic
- `agent/router.py` — CostAwareRouter (difficulty/budget/escalation policy)
- `agent/llm.py` — MockLLM (deterministic, zero-API-key) + AnthropicLLM (real API, optional)
- `tools/registry.py` — example tools (search, calculator, file write, email) with contracts
- `agent/sample_graphs.py` — two demo task graphs (linear chain, wide parallel)
- `eval/run_eval.py` — the harness that produces the numbers above
- `tests.py` — unit tests, including a regression test for a real bug found
  during development (see below)

## Running it

```bash
pip install -r requirements.txt

# Run a single demo trace (mocked LLM, no API key needed)
python main.py --topic "battery storage" --hard --strategy targeted_repair

# Compare strategies
python main.py --strategy naive_replan --hard

# Run the full evaluation harness
python -m eval.run_eval

# Run tests
python -m pytest tests.py -v
```

To use the real Anthropic API instead of the deterministic mock:
```bash
export ANTHROPIC_API_KEY=sk-...
export USE_REAL_LLM=1
python main.py
```

## A real bug this project caught (and the regression test for it)

During development, the dependency-skip logic only checked whether a node's
dependency had `FAILED` — not whether it had been `SKIPPED`. That meant a
node two levels downstream of a permanently-failed step could still execute
on stale/missing upstream data, because its *immediate* dependency was
marked `SKIPPED` rather than `FAILED` and slipped through the check. Fixed
in `executor.py`, with `test_skipped_dependency_also_propagates` in
`tests.py` as a permanent regression guard. I'm including this in the README
deliberately — this is exactly the class of bug that's invisible in a
single-path demo and only surfaces once you write tests for the failure
paths, not just the happy path.

## Design decisions worth discussing in an interview

- **Why difficulty-based routing instead of a learned classifier?** Legibility.
  A hand-tuned threshold + escalation rule is auditable and debuggable; a
  black-box difficulty model adds a second thing that can be wrong. The
  `RouterDecision.reason` field exists specifically so every routing choice
  is explainable in the trace log.
- **Why Design-by-Contract instead of just "ask the LLM to check its work"?**
  Self-critique by the same model that produced the output has a known blind
  spot — it tends to validate its own mistakes. Contracts are independent,
  deterministic, and cheap to run.
- **Why reset `attempts` to 0 when naive_replan discards succeeded work?**
  This models the real failure mode: a from-scratch replanner doesn't know
  those branches previously succeeded, so it has no reason to treat them as
  "already tried." This is what makes the comparison fair rather than
  artificially favorable to targeted repair.
- **Known limitation:** the mock LLM's error-rate model is a simplification
  (linear difficulty scaling). For a production version, the next step would
  be calibrating the router's difficulty threshold against real task outcome
  data rather than a fixed constant.

## Extending this

- Swap in real tools in `tools/registry.py` (keep the contract pattern).
- Add new task graphs in `agent/sample_graphs.py`.
- The `BaseLLM` interface in `agent/llm.py` makes it straightforward to add
  more tiers (e.g. a third "frontier" tier) or a different provider.
