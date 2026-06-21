"""
AgentExecutor: runs a TaskGraph with contract verification and targeted
plan repair.

The key differentiator vs typical agent frameworks (which replan the
*entire* task from scratch on any failure) is REPAIR_SCOPE: when a node
fails or violates its contract, we only re-derive the failed node and its
downstream dependents (the "broken subtree") -- everything upstream and
every independent branch is left untouched. This is cheaper, faster, and
preserves work that was already validated.

Two execution strategies are provided so the eval harness can compare them
head-to-head:
  - "naive_replan": on any failure, regenerate the entire remaining plan
  - "targeted_repair": only regenerate the failed node + its dependents
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time

from agent.models import TaskNode, NodeStatus, TraceEvent
from agent.router import CostAwareRouter
from agent.llm import get_llm
from tools.registry import TOOLS, CONTRACTS


@dataclass
class RunResult:
    nodes: dict[str, TaskNode]
    traces: list[TraceEvent] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    repairs_performed: int = 0
    replans_performed: int = 0
    final_success: bool = False


class TaskGraph:
    def __init__(self, nodes: list[TaskNode]):
        self.nodes: dict[str, TaskNode] = {n.id: n for n in nodes}

    def topo_order(self) -> list[str]:
        visited, order = set(), []

        def visit(nid: str):
            if nid in visited:
                return
            visited.add(nid)
            for dep in self.nodes[nid].depends_on:
                visit(dep)
            order.append(nid)

        for nid in self.nodes:
            visit(nid)
        return order

    def descendants(self, node_id: str) -> set[str]:
        """All nodes that (transitively) depend on node_id -- the 'broken subtree'."""
        result = set()
        changed = True
        while changed:
            changed = False
            for n in self.nodes.values():
                if n.id in result or n.id == node_id:
                    continue
                deps = set(n.depends_on)
                if node_id in deps or deps & result:
                    result.add(n.id)
                    changed = True
        return result


class AgentExecutor:
    def __init__(self, strategy: str = "targeted_repair", max_attempts_per_node: int = 2,
                 budget_usd: float = 1.0, seed: int = 7):
        assert strategy in ("targeted_repair", "naive_replan")
        self.strategy = strategy
        self.max_attempts_per_node = max_attempts_per_node
        self.router = CostAwareRouter(budget_usd=budget_usd)
        self.llm = get_llm()
        self.traces: list[TraceEvent] = []

    def _trace(self, kind: str, node_id: Optional[str], **payload):
        self.traces.append(TraceEvent.now(kind, node_id, **payload))

    def _execute_node(self, node: TaskNode) -> bool:
        """Runs one node end-to-end: route -> call tool -> verify contract. Returns success bool."""
        decision = self.router.decide(node)
        node.model_tier_used = decision.tier
        self._trace("route", node.id, tier=decision.tier, reason=decision.reason)

        node.status = NodeStatus.RUNNING
        node.attempts += 1
        self._trace("node_start", node.id, attempt=node.attempts, tool=node.tool_name)

        contract = CONTRACTS.get(node.tool_name)
        tool_fn = TOOLS.get(node.tool_name)

        # 1. precondition check
        if contract:
            ok, reason = contract.precondition(node.tool_args)
            if not ok:
                node.status = NodeStatus.FAILED
                node.error = f"precondition_failed: {reason}"
                self._trace("contract_violation", node.id, phase="pre", reason=reason)
                return False

        # 2. let the LLM "reason" about the step (drives cost/latency simulation)
        prompt = f"Execute step: {node.description} (difficulty={node.difficulty})"
        if node.difficulty >= 0.55:
            prompt = "HARD " + prompt
        llm_resp = self.llm.complete(prompt, tier=decision.tier)
        node.cost_usd += llm_resp.cost_usd
        node.latency_ms += llm_resp.latency_ms
        self.router.record_spend(llm_resp.cost_usd)

        if "UNCERTAIN_OR_WRONG_ANSWER" in llm_resp.text:
            node.status = NodeStatus.FAILED
            node.error = "llm_low_confidence_or_wrong"
            self._trace("node_end", node.id, status="failed", reason="llm_uncertain")
            return False

        # 3. call the actual tool
        try:
            result = tool_fn(node.tool_args)
        except Exception as e:
            node.status = NodeStatus.FAILED
            node.error = f"tool_exception: {e}"
            self._trace("node_end", node.id, status="failed", reason=str(e))
            return False

        node.result = result

        # 4. postcondition check
        if contract:
            ok, reason = contract.postcondition(node.tool_args, result)
            if not ok:
                node.status = NodeStatus.FAILED
                node.error = f"postcondition_failed: {reason}"
                self._trace("contract_violation", node.id, phase="post", reason=reason)
                return False

        node.status = NodeStatus.SUCCEEDED
        self._trace("node_end", node.id, status="succeeded", tier=decision.tier)
        return True

    def run(self, graph: TaskGraph) -> RunResult:
        repairs = 0
        replans = 0
        order = graph.topo_order()
        i = 0

        while i < len(order):
            nid = order[i]
            node = graph.nodes[nid]

            # skip nodes whose dependency failed (or was itself skipped)
            if any(graph.nodes[d].status in (NodeStatus.FAILED, NodeStatus.SKIPPED)
                   for d in node.depends_on):
                node.status = NodeStatus.SKIPPED
                i += 1
                continue

            success = self._execute_node(node)

            if not success and node.attempts < self.max_attempts_per_node:
                if self.strategy == "targeted_repair":
                    # Only this node + its descendants need to be redone.
                    # Upstream / sibling branches are untouched -> cheaper, faster.
                    affected = {nid} | graph.descendants(nid)
                    for aid in affected:
                        if aid != nid:
                            graph.nodes[aid].status = NodeStatus.PENDING
                    node.status = NodeStatus.REPAIRED
                    self._trace("repair", nid, scope=sorted(affected),
                                scope_size=len(affected), total_nodes=len(graph.nodes))
                    repairs += 1
                    # retry this node immediately (don't advance i)
                    continue
                else:  # naive_replan
                    # Realistic "replan from scratch" behavior: the agent discards
                    # its whole plan state and re-derives everything, including
                    # branches that had already succeeded. This is the actual
                    # failure mode of naive agent frameworks -- it's expensive
                    # precisely because it throws away validated work.
                    all_ids = list(graph.nodes.keys())
                    for rid in all_ids:
                        if graph.nodes[rid].status == NodeStatus.SUCCEEDED:
                            graph.nodes[rid].status = NodeStatus.PENDING
                            graph.nodes[rid].attempts = 0  # redone from scratch, doesn't count toward retry cap
                    node.status = NodeStatus.PENDING
                    self._trace("replan", nid, scope=all_ids, scope_size=len(all_ids),
                                total_nodes=len(graph.nodes))
                    replans += 1
                    i = 0  # restart execution from the top of topo order
                    continue

            i += 1

        total_cost = sum(n.cost_usd for n in graph.nodes.values())
        total_latency = sum(n.latency_ms for n in graph.nodes.values())
        final_success = all(
            n.status in (NodeStatus.SUCCEEDED,) for n in graph.nodes.values()
        )

        return RunResult(
            nodes=graph.nodes,
            traces=self.traces,
            total_cost_usd=total_cost,
            total_latency_ms=total_latency,
            repairs_performed=repairs,
            replans_performed=replans,
            final_success=final_success,
        )
