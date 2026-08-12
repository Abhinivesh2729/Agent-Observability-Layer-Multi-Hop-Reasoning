"""Core observability data model: Observation (a single traced unit of work,
i.e. one node/tool/LLM call) and AgentRun (the full trace for one execution).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ObservationStatus(str, Enum):
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    ERROR = "ERROR"
    SKIPPED = "SKIPPED"


class ObservationType(str, Enum):
    NODE = "NODE"
    LLM = "LLM"
    TOOL = "TOOL"


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    ERROR = "ERROR"


@dataclass
class Observation:
    id: str
    trace_id: str
    run_id: str
    sequence: int
    node_name: str
    node_type: ObservationType
    status: ObservationStatus = ObservationStatus.RUNNING

    start_time: float = field(default_factory=time.time)
    end_time: float | None = None
    duration_ms: float | None = None

    input_data: dict[str, Any] | None = None
    output_data: dict[str, Any] | None = None

    error_type: str | None = None
    error_message: str | None = None
    retry_of: str | None = None

    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_inr: float | None = None

    def finish(self, status: ObservationStatus) -> None:
        self.status = status
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "trace_id": self.trace_id,
            "run_id": self.run_id,
            "sequence": self.sequence,
            "node_name": self.node_name,
            "node_type": self.node_type.value,
            "status": self.status.value,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "retry_of": self.retry_of,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_inr": self.estimated_cost_inr,
        }


@dataclass
class AgentRun:
    run_id: str
    trace_id: str
    query: str
    status: RunStatus = RunStatus.RUNNING

    start_time: float = field(default_factory=time.time)
    end_time: float | None = None

    observations: list[Observation] = field(default_factory=list)
    final_answer: str | None = None
    fatal_error: str | None = None

    demo_simulate_failure: bool = False
    demo_simulate_slow: bool = False

    def metrics(self) -> dict[str, Any]:
        obs = self.observations
        total_duration_ms = (
            round(((self.end_time or time.time()) - self.start_time) * 1000, 1)
        )
        llm_calls = sum(1 for o in obs if o.node_type == ObservationType.LLM)
        tool_calls = sum(1 for o in obs if o.node_type == ObservationType.TOOL)
        input_tokens = sum(o.input_tokens or 0 for o in obs)
        output_tokens = sum(o.output_tokens or 0 for o in obs)
        total_tokens = sum(o.total_tokens or 0 for o in obs)
        total_cost = round(sum(o.estimated_cost_inr or 0.0 for o in obs), 4)
        error_count = sum(1 for o in obs if o.status == ObservationStatus.ERROR)
        retry_count = sum(1 for o in obs if o.retry_of is not None)
        return {
            "total_duration_ms": total_duration_ms,
            "llm_calls": llm_calls,
            "tool_calls": tool_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_inr": total_cost,
            "error_count": error_count,
            "retry_count": retry_count,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "query": self.query,
            "status": self.status.value,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "final_answer": self.final_answer,
            "fatal_error": self.fatal_error,
            "demo_simulate_failure": self.demo_simulate_failure,
            "demo_simulate_slow": self.demo_simulate_slow,
            "observations": [o.to_dict() for o in self.observations],
            "metrics": self.metrics(),
        }
