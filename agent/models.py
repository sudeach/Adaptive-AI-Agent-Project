"""
Core data models for the Adaptive Agent.

The agent represents its work as a TaskGraph: a DAG of TaskNodes.
Each node may call a Tool, which is governed by a Contract
(pre-conditions / post-conditions, Design-by-Contract style).

This file has zero external dependencies on purpose -- it's the
shared vocabulary the rest of the system is built on.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import time
import uuid


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REPAIRED = "repaired"   # node was replaced/patched after a failure
    SKIPPED = "skipped"


@dataclass
class ContractViolation:
    """Raised (as data, not exception) when a tool's output fails its postcondition."""
    tool_name: str
    node_id: str
    reason: str
    observed: Any = None


@dataclass
class ToolContract:
    """
    Design-by-contract wrapper around a tool.

    precondition:  fn(args: dict) -> (ok: bool, reason: str)
    postcondition: fn(args: dict, result: Any) -> (ok: bool, reason: str)

    Both default to "always true" so contracts are opt-in per tool,
    but every tool in this project defines real ones (see tools/).
    """
    precondition: Callable[[dict], tuple[bool, str]] = field(
        default=lambda args: (True, "no precondition defined")
    )
    postcondition: Callable[[dict, Any], tuple[bool, str]] = field(
        default=lambda args, result: (True, "no postcondition defined")
    )


@dataclass
class TaskNode:
    """A single step in the agent's plan."""
    id: str
    description: str
    tool_name: str
    tool_args: dict = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)

    status: NodeStatus = NodeStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    attempts: int = 0
    difficulty: float = 0.5          # 0..1 estimated difficulty, used by router
    model_tier_used: Optional[str] = None
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    @staticmethod
    def new(description: str, tool_name: str, tool_args: dict,
            depends_on: Optional[list[str]] = None, difficulty: float = 0.5) -> "TaskNode":
        return TaskNode(
            id=str(uuid.uuid4())[:8],
            description=description,
            tool_name=tool_name,
            tool_args=tool_args,
            depends_on=depends_on or [],
            difficulty=difficulty,
        )


@dataclass
class TraceEvent:
    """One observability event. Collected centrally so the whole run can be inspected."""
    ts: float
    kind: str            # e.g. "node_start", "node_end", "contract_violation", "repair", "route"
    node_id: Optional[str]
    payload: dict = field(default_factory=dict)

    @staticmethod
    def now(kind: str, node_id: Optional[str], **payload) -> "TraceEvent":
        return TraceEvent(ts=time.time(), kind=kind, node_id=node_id, payload=payload)
