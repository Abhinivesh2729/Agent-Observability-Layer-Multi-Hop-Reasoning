"""FastAPI backend: POST /agent/run starts a traced agent execution in the
background, GET /agent/run/{run_id} polls its current state (partial while
running, complete once finished). Deliberately simple: no delta/cursor
protocol, just the full current trace on every poll.
"""

from __future__ import annotations

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langsmith import trace as ls_trace  # roots each run as one LangSmith trace
from pydantic import BaseModel, Field

from backend.agent.graph import get_graph
from backend.agent.state import init_state
from backend.config import settings
from backend.observability.models import RunStatus
from backend.observability.tracer import create_run, finish_run, get_run

app = FastAPI(title="Agent Observability Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    simulate_failure: bool = False
    simulate_slow: bool = False


class RunResponse(BaseModel):
    run_id: str
    status: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/agent/run", response_model=RunResponse, status_code=202)
def start_run(request: RunRequest, background_tasks: BackgroundTasks) -> RunResponse:
    run = create_run(
        request.query,
        demo_simulate_failure=request.simulate_failure,
        demo_simulate_slow=request.simulate_slow,
    )
    background_tasks.add_task(
        execute_graph,
        run.run_id,
        run.trace_id,
        request.query,
        request.simulate_failure,
        request.simulate_slow,
    )
    return RunResponse(run_id=run.run_id, status=run.status.value)


@app.get("/agent/run/{run_id}")
def get_run_status(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    return run.to_dict()


def execute_graph(
    run_id: str,
    trace_id: str,
    query: str,
    simulate_failure: bool,
    simulate_slow: bool,
) -> None:
    """Runs the LangGraph agent to completion, always leaving the run in a
    terminal SUCCESS/ERROR state — even if something unexpected blows up —
    so a polling client never hangs forever."""
    state = init_state(
        run_id,
        trace_id,
        query,
        max_sub_questions=settings.max_sub_questions,
        demo_simulate_failure=simulate_failure,
        demo_simulate_slow=simulate_slow,
    )
    try:
        graph = get_graph()
        with ls_trace(
            name="agent_run",
            run_type="chain",
            inputs={"query": query},
            metadata={"run_id": run_id, "trace_id": trace_id},
        ) as ls_run:
            final_state = graph.invoke(state)
            ls_run.end(outputs=final_state)
    except Exception as exc:  # unexpected bug, not a modeled agent failure
        finish_run(run_id, status=RunStatus.ERROR, fatal_error=f"Unexpected error: {exc}")
        return

    if final_state.get("fatal_error"):
        finish_run(run_id, status=RunStatus.ERROR, fatal_error=final_state["fatal_error"])
    else:
        finish_run(
            run_id, status=RunStatus.SUCCESS, final_answer=final_state.get("final_answer")
        )
