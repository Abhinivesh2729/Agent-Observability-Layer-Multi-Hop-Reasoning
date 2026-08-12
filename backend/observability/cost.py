"""Central cost calculation. Pricing lives only here, read from config, so it
never needs to be updated in more than one place."""

from __future__ import annotations

from backend.config import settings


def estimate_cost_inr(input_tokens: int, output_tokens: int) -> float:
    """Estimated cost in INR for a single LLM call, given real token counts."""
    input_cost = (input_tokens / 1_000_000) * settings.sarvam_input_cost_per_1m
    output_cost = (output_tokens / 1_000_000) * settings.sarvam_output_cost_per_1m
    return round(input_cost + output_cost, 6)
