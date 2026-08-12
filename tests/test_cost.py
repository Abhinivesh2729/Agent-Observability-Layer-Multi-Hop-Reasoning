from backend.observability.cost import estimate_cost_inr
from backend.config import settings


def test_cost_matches_configured_rates():
    cost = estimate_cost_inr(input_tokens=1_000_000, output_tokens=0)
    assert cost == round(settings.sarvam_input_cost_per_1m, 6)

    cost = estimate_cost_inr(input_tokens=0, output_tokens=1_000_000)
    assert cost == round(settings.sarvam_output_cost_per_1m, 6)


def test_cost_is_zero_for_zero_tokens():
    assert estimate_cost_inr(0, 0) == 0.0


def test_cost_scales_linearly():
    half = estimate_cost_inr(500_000, 500_000)
    full = estimate_cost_inr(1_000_000, 1_000_000)
    assert round(full, 4) == round(half * 2, 4)
