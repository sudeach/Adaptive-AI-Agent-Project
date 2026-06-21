"""
Demo entry point.

Run:
    python main.py
    python main.py --strategy naive_replan
    python main.py --topic "battery storage" --hard --budget 0.01

Prints a step-by-step trace of the agent's run, including routing decisions,
contract violations, and (if any) repairs, plus a final summary.
"""

from __future__ import annotations
import argparse
import json

from agent.executor import AgentExecutor
from agent.sample_graphs import build_research_report_graph
from agent.models import NodeStatus


def main():
    parser = argparse.ArgumentParser(description="Adaptive Agent demo")
    parser.add_argument("--topic", default="renewable energy")
    parser.add_argument("--strategy", choices=["targeted_repair", "naive_replan"],
                         default="targeted_repair")
    parser.add_argument("--hard", action="store_true", help="make tasks harder (more failures)")
    parser.add_argument("--budget", type=float, default=1.0, help="USD budget for the run")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-trace", default="traces/last_run.json")
    args = parser.parse_args()

    graph = build_research_report_graph(topic=args.topic, hard=args.hard)
    executor = AgentExecutor(strategy=args.strategy, budget_usd=args.budget, seed=args.seed)

    print(f"\n=== Running agent | strategy={args.strategy} | topic='{args.topic}' "
          f"| hard={args.hard} | budget=${args.budget} ===\n")

    result = executor.run(graph)

    for ev in result.traces:
        line = f"[{ev.kind:18s}] node={ev.node_id or '-':10s} {ev.payload}"
        print(line)

    print("\n--- Final node states ---")
    for n in result.nodes.values():
        print(f"  {n.description[:45]:45s} status={n.status.value:10s} "
              f"tier={n.model_tier_used} attempts={n.attempts} "
              f"cost=${n.cost_usd:.4f} latency={n.latency_ms:.0f}ms")

    print("\n--- Summary ---")
    print(f"  Final success:      {result.final_success}")
    print(f"  Total cost:         ${result.total_cost_usd:.4f}")
    print(f"  Total latency:      {result.total_latency_ms:.0f} ms")
    print(f"  Repairs performed:  {result.repairs_performed}")
    print(f"  Replans performed:  {result.replans_performed}")

    import os
    os.makedirs("traces", exist_ok=True)
    with open(args.save_trace, "w") as f:
        json.dump([{"ts": e.ts, "kind": e.kind, "node_id": e.node_id, "payload": e.payload}
                   for e in result.traces], f, indent=2)
    print(f"\nTrace saved to {args.save_trace}")


if __name__ == "__main__":
    main()
