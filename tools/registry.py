"""
Tools available to the agent, each wrapped in a ToolContract.

A "tool" here is any function the agent can call (search, calculator,
file write, API call...). In a real deployment these would hit real
services; here they're simulated but the contract-checking logic is real
and is the part worth showing off.
"""

from __future__ import annotations
import random
from agent.models import ToolContract


# ---- simulated external world (deterministic per-seed) ----
_rng = random.Random(42)


def _tool_web_search(args: dict) -> dict:
    query = args["query"]
    # simulate occasionally returning empty/garbage results
    if _rng.random() < 0.15:
        return {"results": []}
    return {"results": [f"snippet about {query} #{i}" for i in range(3)]}


def _tool_calculator(args: dict) -> dict:
    expr = args["expression"]
    try:
        # NOTE: eval is used here only on synthetic, internally-generated
        # arithmetic strings for demo purposes -- never on untrusted input.
        value = eval(expr, {"__builtins__": {}})
    except Exception as e:
        return {"error": str(e)}
    # simulate occasional silent wrong answers (e.g. unit/precision bugs)
    if _rng.random() < 0.1:
        value = value + 1
    return {"value": value}


def _tool_write_file(args: dict) -> dict:
    # simulated filesystem
    if _rng.random() < 0.05:
        return {"written": False, "reason": "disk_error_simulated"}
    return {"written": True, "path": args["path"], "bytes": len(args.get("content", ""))}


def _tool_send_email(args: dict) -> dict:
    if "@" not in args.get("to", ""):
        return {"sent": False, "reason": "invalid_address"}
    return {"sent": True, "to": args["to"]}


TOOLS = {
    "web_search": _tool_web_search,
    "calculator": _tool_calculator,
    "write_file": _tool_write_file,
    "send_email": _tool_send_email,
}


# ---- contracts: this is the "verifiable tool-use" layer ----

def _search_pre(args: dict) -> tuple[bool, str]:
    if not args.get("query"):
        return False, "missing required arg 'query'"
    return True, "ok"


def _search_post(args: dict, result: dict) -> tuple[bool, str]:
    if not result.get("results"):
        return False, "postcondition violated: expected non-empty results"
    return True, "ok"


def _calc_pre(args: dict) -> tuple[bool, str]:
    if "expression" not in args:
        return False, "missing required arg 'expression'"
    return True, "ok"


def _calc_post(args: dict, result: dict) -> tuple[bool, str]:
    if "error" in result:
        return False, f"calculator raised: {result['error']}"
    if "value" not in result:
        return False, "postcondition violated: no value returned"
    return True, "ok"


def _write_pre(args: dict) -> tuple[bool, str]:
    if not args.get("path", "").endswith((".txt", ".md", ".json")):
        return False, "precondition violated: unsupported file extension"
    return True, "ok"


def _write_post(args: dict, result: dict) -> tuple[bool, str]:
    if not result.get("written"):
        return False, f"postcondition violated: write failed ({result.get('reason')})"
    return True, "ok"


def _email_pre(args: dict) -> tuple[bool, str]:
    if "to" not in args or "@" not in args["to"]:
        return False, "precondition violated: invalid recipient"
    return True, "ok"


def _email_post(args: dict, result: dict) -> tuple[bool, str]:
    if not result.get("sent"):
        return False, f"postcondition violated: email not sent ({result.get('reason')})"
    return True, "ok"


CONTRACTS = {
    "web_search": ToolContract(precondition=_search_pre, postcondition=_search_post),
    "calculator": ToolContract(precondition=_calc_pre, postcondition=_calc_post),
    "write_file": ToolContract(precondition=_write_pre, postcondition=_write_post),
    "send_email": ToolContract(precondition=_email_pre, postcondition=_email_post),
}
