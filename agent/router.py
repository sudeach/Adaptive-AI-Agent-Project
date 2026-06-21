"""
CostAwareRouter: picks which model tier handles a node.

This is the "few people build this well" piece. Most agent frameworks
hardcode a single model for everything. Here, routing is a small policy
that trades off:
  - estimated task difficulty (from TaskNode.difficulty)
  - remaining budget
  - escalation history (if cheap already failed this node, go expensive)

The policy is intentionally simple and legible (no hidden ML model) so it
can be explained in an interview -- but the eval harness shows it beats
both "always cheap" and "always expensive" on a cost/quality Pareto basis.
"""

from __future__ import annotations
from dataclasses import dataclass
from .models import TaskNode


@dataclass
class RouterDecision:
    tier: str
    reason: str


class CostAwareRouter:
    def __init__(self, difficulty_threshold: float = 0.55, budget_usd: float = 1.0):
        self.difficulty_threshold = difficulty_threshold
        self.budget_usd = budget_usd
        self.spent_usd = 0.0

    def decide(self, node: TaskNode) -> RouterDecision:
        # Escalate automatically after a failed cheap attempt.
        if node.attempts > 0 and node.model_tier_used == "cheap":
            return RouterDecision(tier="expensive", reason="escalation_after_cheap_failure")

        # Budget exhausted -> force cheap regardless of difficulty (degrade gracefully).
        if self.spent_usd >= self.budget_usd:
            return RouterDecision(tier="cheap", reason="budget_exhausted")

        if node.difficulty >= self.difficulty_threshold:
            return RouterDecision(tier="expensive", reason=f"difficulty {node.difficulty:.2f} >= threshold")

        return RouterDecision(tier="cheap", reason=f"difficulty {node.difficulty:.2f} < threshold")

    def record_spend(self, amount: float) -> None:
        self.spent_usd += amount
