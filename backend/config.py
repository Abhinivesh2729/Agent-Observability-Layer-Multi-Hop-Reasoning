"""Central configuration for the agent observability demo.

All tunables (model, pricing, timeouts, demo delays) live here so they are
never hardcoded in multiple places. Values come from environment variables
(loaded from `.env`), with sensible defaults matching current Sarvam pricing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class Settings:
    sarvam_api_key: str
    sarvam_model: str
    sarvam_base_url: str

    sarvam_input_cost_per_1m: float
    sarvam_output_cost_per_1m: float

    max_sub_questions: int
    demo_slow_delay_seconds: float
    poll_interval_seconds: float

    wikipedia_user_agent: str

    backend_host: str
    backend_port: int
    backend_url: str


def _load_settings() -> Settings:
    return Settings(
        sarvam_api_key=os.getenv("SARVAM_API_KEY", ""),
        sarvam_model=os.getenv("SARVAM_MODEL", "sarvam-105b"),
        sarvam_base_url=os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai"),
        sarvam_input_cost_per_1m=float(os.getenv("SARVAM_INPUT_COST_PER_1M", "29.28")),
        sarvam_output_cost_per_1m=float(os.getenv("SARVAM_OUTPUT_COST_PER_1M", "73.2")),
        max_sub_questions=int(os.getenv("MAX_SUB_QUESTIONS", "2")),
        demo_slow_delay_seconds=float(os.getenv("DEMO_SLOW_DELAY_SECONDS", "6.0")),
        poll_interval_seconds=float(os.getenv("POLL_INTERVAL_SECONDS", "0.7")),
        wikipedia_user_agent=os.getenv(
            "WIKIPEDIA_USER_AGENT",
            "MultiHopResearchAgent/1.0 (agent-observability-demo)",
        ),
        backend_host=os.getenv("BACKEND_HOST", "0.0.0.0"),
        backend_port=int(os.getenv("BACKEND_PORT", "8000")),
        backend_url=os.getenv("BACKEND_URL", "http://127.0.0.1:8000"),
    )


settings = _load_settings()
