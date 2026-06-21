"""
Sample TaskGraphs used by the demo (main.py) and the eval harness.

build_research_report_graph() models a realistic multi-step agent job:
research a topic -> compute a derived stat -> write a report -> email it.
This has both independent branches (two searches) and a long dependent
chain (write depends on both searches + calc), which is exactly the shape
where "targeted repair" pays off vs "naive replan".
"""

from __future__ import annotations
from agent.models import TaskNode
from agent.executor import TaskGraph


def build_research_report_graph(topic: str = "renewable energy", hard: bool = False) -> TaskGraph:
    d = 0.75 if hard else 0.3

    search1 = TaskNode.new(
        description=f"Search background info on {topic}",
        tool_name="web_search",
        tool_args={"query": f"{topic} overview"},
        difficulty=d,
    )
    search2 = TaskNode.new(
        description=f"Search recent stats on {topic}",
        tool_name="web_search",
        tool_args={"query": f"{topic} statistics 2026"},
        difficulty=d,
    )
    calc = TaskNode.new(
        description="Compute year-over-year growth percentage",
        tool_name="calculator",
        tool_args={"expression": "(120 - 100) / 100 * 100"},
        depends_on=[],
        difficulty=d * 0.8,
    )
    write = TaskNode.new(
        description="Write the synthesized report to disk",
        tool_name="write_file",
        tool_args={"path": "report.md", "content": f"Report on {topic}"},
        depends_on=[search1.id, search2.id, calc.id],
        difficulty=d * 0.6,
    )
    email = TaskNode.new(
        description="Email the report to stakeholder",
        tool_name="send_email",
        tool_args={"to": "stakeholder@example.com"},
        depends_on=[write.id],
        difficulty=0.2,
    )

    return TaskGraph([search1, search2, calc, write, email])


def build_wide_parallel_graph(n_branches: int = 5, hard: bool = True) -> TaskGraph:
    """
    n_branches independent search branches feed into one aggregator, which
    feeds into write -> email. This shape is where targeted repair's
    advantage is most visible: if ONE branch fails late (after several
    other branches have already succeeded), naive_replan throws away all
    the topologically-later successful work and redoes it, while
    targeted_repair only redoes the failed branch + the shared downstream
    chain.
    """
    d = 0.75 if hard else 0.3
    branch_nodes = []
    for i in range(n_branches):
        n = TaskNode.new(
            description=f"Research branch {i}",
            tool_name="web_search",
            tool_args={"query": f"branch {i} topic"},
            difficulty=d,
        )
        branch_nodes.append(n)

    aggregate = TaskNode.new(
        description="Aggregate all branch findings",
        tool_name="calculator",
        tool_args={"expression": f"{n_branches} * 10"},
        depends_on=[n.id for n in branch_nodes],
        difficulty=d * 0.7,
    )
    write = TaskNode.new(
        description="Write aggregated report",
        tool_name="write_file",
        tool_args={"path": "wide_report.md", "content": "aggregated"},
        depends_on=[aggregate.id],
        difficulty=d * 0.5,
    )
    email = TaskNode.new(
        description="Email final report",
        tool_name="send_email",
        tool_args={"to": "stakeholder@example.com"},
        depends_on=[write.id],
        difficulty=0.2,
    )

    return TaskGraph(branch_nodes + [aggregate, write, email])
