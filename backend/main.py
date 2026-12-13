import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from agents.tools import TOOL_REGISTRY
from models.schemas import (
    AgentRun,
    ApprovalRequest,
    HealthResponse,
    RunStatus,
    StartWorkflowRequest,
    StepStatus,
    ToolDefinition,
)
from workflows.workflow_engine import (
    delete_run,
    get_run,
    list_runs,
    resolve_approval,
    run_agent_async,
    store_run,
)

load_dotenv()

app = FastAPI(title="Agentic AI Automation Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Agentic AI Automation Platform API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        features={
            "anthropic_agent": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "local_mode": True,
            "human_approval": True,
            "tool_calling": True,
        },
    )


@app.get("/tools", response_model=list[ToolDefinition])
async def list_tools():
    return [
        ToolDefinition(
            name=name,
            description=info["description"],
            requires_approval=info["requires_approval"],
            parameters=info["input_schema"],
        )
        for name, info in TOOL_REGISTRY.items()
    ]


@app.post("/runs", response_model=AgentRun)
async def start_run(req: StartWorkflowRequest, background_tasks: BackgroundTasks):
    run = AgentRun(
        workflow_name=req.workflow_name,
        goal=req.goal,
        status=RunStatus.running,
        created_at=_now(),
        updated_at=_now(),
    )
    store_run(run)
    background_tasks.add_task(
        run_agent_async,
        run,
        req.require_approval_for,
    )
    return run


@app.get("/runs", response_model=list[AgentRun])
async def get_runs():
    return list_runs()


@app.get("/runs/{run_id}", response_model=AgentRun)
async def get_run_detail(run_id: str):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.post("/runs/{run_id}/steps/{step_id}/approve")
async def approve_step(run_id: str, step_id: str, req: ApprovalRequest):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    step = next((s for s in run.steps if s.step_id == step_id), None)
    if not step:
        raise HTTPException(status_code=404, detail="Step not found")

    if step.status not in (StepStatus.awaiting_approval,):
        raise HTTPException(status_code=400, detail=f"Step is not awaiting approval (status: {step.status})")

    resolved = resolve_approval(run_id, step_id, req.approved)
    return {
        "message": f"Step {'approved' if req.approved else 'rejected'}",
        "resolved": resolved,
        "run_id": run_id,
        "step_id": step_id,
    }


@app.delete("/runs/{run_id}")
async def cancel_run(run_id: str):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status == RunStatus.running:
        run.status = RunStatus.cancelled
        run.updated_at = _now()
        store_run(run)
    delete_run(run_id)
    return {"message": f"Run {run_id} cancelled and removed"}
