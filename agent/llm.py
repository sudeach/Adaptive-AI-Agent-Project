"""
LLM client abstraction.

Two tiers are exposed: "cheap" and "expensive". The CostAwareRouter decides
which tier handles a given node based on an estimated difficulty score.

By default this uses a deterministic MockLLM so the whole project runs
with zero API keys and is fully reproducible for the eval harness.
Swap in AnthropicLLM (uses the real API) by setting USE_REAL_LLM=1.
"""

from __future__ import annotations
import os
import random
import time
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    tier: str
    cost_usd: float
    latency_ms: float


# Rough $ / 1K tokens, illustrative only (cheap = Haiku-class, expensive = Opus-class)
TIER_COST_PER_CALL = {
    "cheap": 0.0008,
    "expensive": 0.015,
}
TIER_BASE_LATENCY_MS = {
    "cheap": 180,
    "expensive": 900,
}


class BaseLLM:
    def complete(self, prompt: str, tier: str) -> LLMResponse:
        raise NotImplementedError


class MockLLM(BaseLLM):
    """
    Deterministic stand-in for a real model. Simulates the realistic dynamic
    that matters for this project: cheap models have a higher error rate on
    hard tasks, expensive models are slower/costlier but more reliable.
    """

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)

    def complete(self, prompt: str, tier: str) -> LLMResponse:
        start = time.time()
        # simulate "thinking"
        time.sleep(0.001)
        difficulty_hint = prompt.count("HARD") + prompt.count("hard")
        error_rate = 0.35 if tier == "cheap" else 0.05
        error_rate += 0.1 * difficulty_hint if tier == "cheap" else 0.02 * difficulty_hint
        failed = self.rng.random() < min(error_rate, 0.9)

        if failed:
            text = f"[{tier}-model] UNCERTAIN_OR_WRONG_ANSWER"
        else:
            text = f"[{tier}-model] OK: completed '{prompt[:40]}...'"

        latency = TIER_BASE_LATENCY_MS[tier] * (1 + self.rng.random() * 0.3)
        return LLMResponse(
            text=text,
            tier=tier,
            cost_usd=TIER_COST_PER_CALL[tier],
            latency_ms=latency,
        )


class AnthropicLLM(BaseLLM):
    """Real API client. Requires ANTHROPIC_API_KEY in environment."""

    def __init__(self):
        import anthropic  # imported lazily so the project works without the package installed
        self.client = anthropic.Anthropic()
        self.model_map = {
            "cheap": "claude-haiku-4-5-20251001",
            "expensive": "claude-sonnet-4-6",
        }

    def complete(self, prompt: str, tier: str) -> LLMResponse:
        start = time.time()
        resp = self.client.messages.create(
            model=self.model_map[tier],
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.time() - start) * 1000
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        # crude cost estimate from usage
        usage = resp.usage
        cost = usage.input_tokens * 0.000003 + usage.output_tokens * 0.000015
        return LLMResponse(text=text, tier=tier, cost_usd=cost, latency_ms=latency_ms)


def get_llm() -> BaseLLM:
    if os.environ.get("USE_REAL_LLM") == "1":
        return AnthropicLLM()
    return MockLLM()
