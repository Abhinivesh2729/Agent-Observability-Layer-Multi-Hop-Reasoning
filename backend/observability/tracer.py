"""In-memory tracer: creates AgentRun records and appends Observations to them
in real time (so a concurrent HTTP poll can see partial progress mid-run).

Deliberately simple: a single process-wide dict behind a lock. No external
observability platform — the point of this project is to make the mechanics
of tracing visible, not to depend on one.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy

from langsmith import trace as ls_trace  # optional LangSmith mirror of every observation

from backend.observability.models import (
    AgentRun,
    Observation,
    ObservationStatus,
    ObservationType,
    RunStatus,
)

_LOCK = threading.RLock()
_RUN_STORE: dict[str, AgentRun] = {}
_SEQUENCE_COUNTERS: dict[str, int] = {}

# Maps our ObservationType to LangSmith's run_type vocabulary.
_LANGSMITH_RUN_TYPE = {
    ObservationType.NODE: "chain",
    ObservationType.LLM: "llm",
    ObservationType.TOOL: "tool",
}


def create_run(
    query: str,
    *,
    demo_simulate_failure: bool = False,
    demo_simulate_slow: bool = False,
) -> AgentRun:
    run_id = uuid.uuid4().hex[:12]
    trace_id = uuid.uuid4().hex[:12]
    run = AgentRun(
        run_id=run_id,
        trace_id=trace_id,
        query=query,
        demo_simulate_failure=demo_simulate_failure,
        demo_simulate_slow=demo_simulate_slow,
    )
    with _LOCK:
        _RUN_STORE[run_id] = run
        _SEQUENCE_COUNTERS[run_id] = 0
    return run


def get_run(run_id: str) -> AgentRun | None:
    """Returns a deep-copied snapshot, safe to read/serialize concurrently
    while the background execution thread is still mutating the live run."""
    with _LOCK:
        run = _RUN_STORE.get(run_id)
        return deepcopy(run) if run is not None else None


def finish_run(run_id: str, *, status: RunStatus, final_answer: str | None = None,
                fatal_error: str | None = None) -> None:
    with _LOCK:
        run = _RUN_STORE.get(run_id)
        if run is None:
            return
        run.status = status
        run.final_answer = final_answer
        run.fatal_error = fatal_error
        run.end_time = time.time()


def _next_sequence(run_id: str) -> int:
    with _LOCK:
        _SEQUENCE_COUNTERS[run_id] = _SEQUENCE_COUNTERS.get(run_id, 0) + 1
        return _SEQUENCE_COUNTERS[run_id]


@contextmanager
def observe(
    run_id: str,
    node_name: str,
    node_type: ObservationType,
    *,
    input_data: dict | None = None,
    model: str | None = None,
    retry_of: str | None = None,
) -> Iterator[Observation]:
    """Wrap one traced unit of work (a node, tool call, or LLM call).

    Usage:
        with observe(run_id, "research", ObservationType.TOOL, input_data={...}) as obs:
            result = do_the_work()
            obs.output_data = {...}

    The Observation is appended to the run immediately (status=RUNNING) so a
    concurrent poll can see it before the work completes. On exception, the
    Observation is marked ERROR with the exception's type/message and the
    exception is re-raised — this function never swallows errors; retry
    decisions belong to the caller.
    """
    with _LOCK:
        run = _RUN_STORE.get(run_id)
        if run is None:
            raise KeyError(f"Unknown run_id: {run_id}")

    obs = Observation(
        id=uuid.uuid4().hex[:12],
        trace_id=run.trace_id,
        run_id=run_id,
        sequence=_next_sequence(run_id),
        node_name=node_name,
        node_type=node_type,
        input_data=input_data,
        model=model,
        retry_of=retry_of,
    )
    with _LOCK:
        run.observations.append(obs)

    # Mirrors this observation to LangSmith; no-ops entirely if tracing is unconfigured.
    with ls_trace(
        name=node_name,
        run_type=_LANGSMITH_RUN_TYPE[node_type],
        inputs=input_data,
        metadata={"run_id": run_id, "trace_id": run.trace_id},
    ) as ls_run:
        try:
            yield obs
            obs.finish(ObservationStatus.SUCCESS)
            ls_run.end(outputs=obs.output_data)
        except Exception as exc:
            obs.error_type = type(exc).__name__
            obs.error_message = str(exc)
            obs.finish(ObservationStatus.ERROR)
            raise
