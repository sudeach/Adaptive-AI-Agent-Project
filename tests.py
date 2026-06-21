"""
Unit tests. Run with: pytest -q

These deliberately test the parts that are easy to get subtly wrong in an
agent framework: dependency-skip propagation, repair-scope correctness,
and contract enforcement -- not just "does it run."
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.models import TaskNode, NodeStatus
from agent.executor import TaskGraph, AgentExecutor
from agent.router import CostAwareRouter
from agent.sample_graphs import build_research_report_graph, build_wide_parallel_graph


def test_descendants_finds_full_downstream_subtree():
    a = TaskNode.new("a", "calculator", {"expression": "1+1"})
    b = TaskNode.new("b", "calculator", {"expression": "1+1"}, depends_on=[a.id])
    c = TaskNode.new("c", "calculator", {"expression": "1+1"}, depends_on=[b.id])
    d = TaskNode.new("d", "calculator", {"expression": "1+1"})  # independent
    graph = TaskGraph([a, b, c, d])
    assert graph.descendants(a.id) == {b.id, c.id}
    assert graph.descendants(d.id) == set()


def test_failed_dependency_skips_downstream_node():
    bad = TaskNode.new("bad calc", "calculator", {"expression": "1/0"})
    downstream = TaskNode.new("downstream", "write_file",
                               {"path": "x.txt", "content": "y"}, depends_on=[bad.id])
    graph = TaskGraph([bad, downstream])
    executor = AgentExecutor(strategy="targeted_repair", max_attempts_per_node=1)
    result = executor.run(graph)
    assert result.nodes[downstream.id].status in (NodeStatus.SKIPPED, NodeStatus.FAILED)
    assert not result.final_success


def test_skipped_dependency_also_propagates():
    """Regression test for a real bug found during development: a node whose
    dependency was SKIPPED (not just FAILED) must also be skipped, not run."""
    bad = TaskNode.new("bad calc", "calculator", {"expression": "1/0"})
    mid = TaskNode.new("mid", "write_file", {"path": "x.txt", "content": "y"}, depends_on=[bad.id])
    leaf = TaskNode.new("leaf", "send_email", {"to": "a@b.com"}, depends_on=[mid.id])
    graph = TaskGraph([bad, mid, leaf])
    executor = AgentExecutor(strategy="targeted_repair", max_attempts_per_node=1)
    result = executor.run(graph)
    assert result.nodes[mid.id].status == NodeStatus.SKIPPED
    assert result.nodes[leaf.id].status == NodeStatus.SKIPPED  # must NOT have run


def test_contract_precondition_blocks_bad_args():
    node = TaskNode.new("search with no query", "web_search", {})  # missing required 'query'
    graph = TaskGraph([node])
    executor = AgentExecutor(strategy="targeted_repair", max_attempts_per_node=1)
    result = executor.run(graph)
    assert result.nodes[node.id].status == NodeStatus.FAILED
    assert "precondition" in result.nodes[node.id].error


def test_router_escalates_after_cheap_failure():
    router = CostAwareRouter(difficulty_threshold=0.9, budget_usd=10.0)  # force cheap initially
    node = TaskNode.new("easy task", "calculator", {"expression": "1+1"}, difficulty=0.1)
    first = router.decide(node)
    assert first.tier == "cheap"
    node.attempts = 1
    node.model_tier_used = "cheap"
    second = router.decide(node)
    assert second.tier == "expensive"
    assert "escalation" in second.reason


def test_router_respects_budget_exhaustion():
    router = CostAwareRouter(difficulty_threshold=0.0, budget_usd=0.001)  # any difficulty -> expensive normally
    router.spent_usd = 1.0  # already over budget
    node = TaskNode.new("hard task", "calculator", {"expression": "1+1"}, difficulty=0.99)
    decision = router.decide(node)
    assert decision.tier == "cheap"
    assert decision.reason == "budget_exhausted"


def test_full_graph_runs_without_crashing_both_strategies():
    for strategy in ("targeted_repair", "naive_replan"):
        graph = build_research_report_graph(hard=True)
        executor = AgentExecutor(strategy=strategy, max_attempts_per_node=3, seed=1)
        result = executor.run(graph)
        assert result.total_cost_usd >= 0
        assert len(result.traces) > 0


def test_wide_graph_runs():
    graph = build_wide_parallel_graph(n_branches=4, hard=True)
    executor = AgentExecutor(strategy="targeted_repair", max_attempts_per_node=3, seed=3)
    result = executor.run(graph)
    assert len(result.nodes) == 4 + 3  # branches + aggregate + write + email


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
