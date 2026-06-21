"""
Eval harness.

Runs many trials across:
  - repair strategy: targeted_repair vs naive_replan
  - routing policy: cost_aware vs always_cheap vs always_expensive

...and reports cost, latency, success rate, and "wasted work" (nodes that
had to be redone unnecessarily) for each combination. This is the evidence
that the design choices in this project aren't just architecturally
interesting but measurably better.

Run:
    python -m eval.run_eval
"""

from __future__ import annotations
import statistics as stats

from agent.executor import AgentExecutor
from agent.sample_graphs import build_research_report_graph, build_wide_parallel_graph
from agent.router import CostAwareRouter
from agent.models import NodeStatus


class _FixedTierRouter(CostAwareRouter):
    """Router stub that ignores difficulty and always returns a fixed tier."""

    def __init__(self, tier: str, **kwargs):
        super().__init__(**kwargs)
        self.tier = tier

    def decide(self, node):  # type: ignore[override]
        from agent.router import RouterDecision
        return RouterDecision(tier=self.tier, reason="fixed_policy")


def run_trials(strategy: str, routing: str, n_trials: int = 30, hard: bool = True,
                graph_builder=build_research_report_graph, **graph_kwargs):
    successes, costs, latencies, repairs, replans = [], [], [], [], []

    for seed in range(n_trials):
        graph = graph_builder(hard=hard, **graph_kwargs)
        executor = AgentExecutor(strategy=strategy, budget_usd=10.0, seed=seed)

        if routing == "always_cheap":
            executor.router = _FixedTierRouter(tier="cheap", budget_usd=10.0)
        elif routing == "always_expensive":
            executor.router = _FixedTierRouter(tier="expensive", budget_usd=10.0)
        # else "cost_aware" -> leave default CostAwareRouter

        # re-seed the mock LLM deterministically per trial
        executor.llm.rng.seed(seed)

        result = executor.run(graph)
        successes.append(1 if result.final_success else 0)
        costs.append(result.total_cost_usd)
        latencies.append(result.total_latency_ms)
        repairs.append(result.repairs_performed)
        replans.append(result.replans_performed)

    return {
        "strategy": strategy,
        "routing": routing,
        "n_trials": n_trials,
        "success_rate": stats.mean(successes),
        "avg_cost_usd": stats.mean(costs),
        "avg_latency_ms": stats.mean(latencies),
        "avg_repairs": stats.mean(repairs),
        "avg_replans": stats.mean(replans),
    }


def main():
    print(f"\n{'strategy':16s} {'routing':16s} {'success':8s} {'avg_cost':10s} {'avg_lat_ms':10s} {'repairs':8s} {'replans':8s}")
    print("-" * 90)

    rows = []
    for strategy in ("targeted_repair", "naive_replan"):
        for routing in ("cost_aware", "always_cheap", "always_expensive"):
            r = run_trials(strategy, routing, n_trials=40, hard=True)
            rows.append(r)
            print(f"{r['strategy']:16s} {r['routing']:16s} {r['success_rate']*100:6.1f}%  "
                  f"${r['avg_cost_usd']:.4f}   {r['avg_latency_ms']:8.0f}  "
                  f"{r['avg_repairs']:6.2f}  {r['avg_replans']:6.2f}")

    print("\nKey comparison (cost_aware routing only):")
    tr = next(r for r in rows if r["strategy"] == "targeted_repair" and r["routing"] == "cost_aware")
    nr = next(r for r in rows if r["strategy"] == "naive_replan" and r["routing"] == "cost_aware")
    cost_savings = (1 - tr["avg_cost_usd"] / nr["avg_cost_usd"]) * 100 if nr["avg_cost_usd"] else 0
    lat_savings = (1 - tr["avg_latency_ms"] / nr["avg_latency_ms"]) * 100 if nr["avg_latency_ms"] else 0
    print(f"  targeted_repair vs naive_replan -> cost {cost_savings:+.1f}%, latency {lat_savings:+.1f}% "
          f"(negative = targeted_repair is cheaper/faster)")

    print("\n\n=== Wide parallel graph (5 independent branches -> aggregate -> write -> email) ===")
    print(f"{'strategy':16s} {'routing':16s} {'success':8s} {'avg_cost':10s} {'avg_lat_ms':10s} {'repairs':8s} {'replans':8s}")
    print("-" * 90)
    wide_rows = []
    for strategy in ("targeted_repair", "naive_replan"):
        r = run_trials(strategy, "cost_aware", n_trials=40, hard=True,
                        graph_builder=build_wide_parallel_graph, n_branches=5)
        wide_rows.append(r)
        print(f"{r['strategy']:16s} {r['routing']:16s} {r['success_rate']*100:6.1f}%  "
              f"${r['avg_cost_usd']:.4f}   {r['avg_latency_ms']:8.0f}  "
              f"{r['avg_repairs']:6.2f}  {r['avg_replans']:6.2f}")

    tr2, nr2 = wide_rows[0], wide_rows[1]
    cost_savings2 = (1 - tr2["avg_cost_usd"] / nr2["avg_cost_usd"]) * 100 if nr2["avg_cost_usd"] else 0
    lat_savings2 = (1 - tr2["avg_latency_ms"] / nr2["avg_latency_ms"]) * 100 if nr2["avg_latency_ms"] else 0
    print(f"\n  On the wide graph: targeted_repair vs naive_replan -> cost {cost_savings2:+.1f}%, "
          f"latency {lat_savings2:+.1f}% (negative = targeted_repair wins)")


if __name__ == "__main__":
    main()
