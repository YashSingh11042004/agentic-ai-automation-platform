"""In-memory run store and async execution engine."""
import asyncio
from datetime import datetime, timezone
from typing import Any

from models.schemas import AgentRun, ExecutionStep, RunStatus, StepStatus

# run_id -> AgentRun
_runs: dict[str, AgentRun] = {}
# run_id -> asyncio.Event for approval gate
_approval_events: dict[str, asyncio.Event] = {}
_approval_decisions: dict[str, bool] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def store_run(run: AgentRun) -> None:
    _runs[run.run_id] = run


def get_run(run_id: str) -> AgentRun | None:
    return _runs.get(run_id)


def list_runs() -> list[AgentRun]:
    return sorted(_runs.values(), key=lambda r: r.created_at or "", reverse=True)


def delete_run(run_id: str) -> bool:
    if run_id in _runs:
        del _runs[run_id]
        return True
    return False


def _sync_update(run: AgentRun) -> None:
    _runs[run.run_id] = run


def _sync_approval_needed(run: AgentRun, step: ExecutionStep) -> bool:
    # In async context this is called from a thread — we auto-approve for sync fallback
    return True


async def run_agent_async(
    run: AgentRun,
    require_approval_for: list[str],
) -> None:
    import os
    from agents.base_agent import run_agent_anthropic, run_agent_local

    loop = asyncio.get_event_loop()

    def on_update(r: AgentRun) -> None:
        _runs[r.run_id] = r

    if os.environ.get("ANTHROPIC_API_KEY"):
        def on_approval(r: AgentRun, step: ExecutionStep) -> bool:
            # Create an event and wait for HTTP approval endpoint to resolve it
            event = asyncio.Event()
            _approval_events[f"{r.run_id}:{step.step_id}"] = event
            # Block the thread until event is set (via approve_step endpoint)
            future = asyncio.run_coroutine_threadsafe(
                _wait_for_approval(r.run_id, step.step_id), loop
            )
            return future.result(timeout=int(os.environ.get("HUMAN_APPROVAL_TIMEOUT_SECONDS", 300)))

        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: run_agent_anthropic(run, require_approval_for, on_update, on_approval),
        )
    else:
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: run_agent_local(run, on_update),
        )


async def _wait_for_approval(run_id: str, step_id: str) -> bool:
    key = f"{run_id}:{step_id}"
    timeout = int(__import__("os").environ.get("HUMAN_APPROVAL_TIMEOUT_SECONDS", 300))
    try:
        event = _approval_events.get(key, asyncio.Event())
        _approval_events[key] = event
        await asyncio.wait_for(event.wait(), timeout=timeout)
        return _approval_decisions.get(key, False)
    except asyncio.TimeoutError:
        return False


def resolve_approval(run_id: str, step_id: str, approved: bool) -> bool:
    key = f"{run_id}:{step_id}"
    _approval_decisions[key] = approved
    event = _approval_events.get(key)
    if event:
        event.set()
        return True
    return False
