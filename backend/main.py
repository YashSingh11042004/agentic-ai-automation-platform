"""
Agentic AI Automation Platform — FastAPI application entry point.
"""
import asyncio
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from agents.base_agent import run_agent_anthropic, run_agent_local
from agents.tools import TOOL_REGISTRY, tool_requires_approval
from config import get_settings
from database.crud import (
    complete_step_record,
    create_run_record,
    create_step_record,
    get_platform_stats,
    get_run_record,
    get_template,
    increment_template_use,
    list_run_records,
    list_steps_for_run,
    list_templates,
    seed_default_templates,
    update_run_record,
)
from database.models import RunStatus, StepStatus
from database.session import get_db, init_db
from middleware.logging_middleware import LoggingMiddleware
from models.schemas import (
    AgentRun,
    ApprovalRequest,
    ExecutionStep,
    RunStatus as SchemaRunStatus,
    StartWorkflowRequest,
    StepStatus as SchemaStepStatus,
)
from workflows.templates import BUILT_IN_TEMPLATES
from workflows.workflow_engine import (
    delete_run,
    get_run,
    list_runs,
    resolve_approval,
    run_agent_async,
    store_run,
)

load_dotenv()
settings = get_settings()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade agentic AI automation platform. "
        "Define workflows, let Claude autonomously call tools, and maintain human oversight "
        "with configurable approval gates for sensitive operations."
    ),
    openapi_tags=[
        {"name": "Health", "description": "System health and analytics"},
        {"name": "Runs", "description": "Agent workflow runs"},
        {"name": "Tools", "description": "Available tools registry"},
        {"name": "Templates", "description": "Pre-built workflow templates"},
    ],
)

app.add_middleware(LoggingMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


@app.on_event("startup")
async def startup():
    init_db()
    db = next(get_db())
    seed_default_templates(db)
    db.close()
    Path(settings.log_dir).mkdir(exist_ok=True)


@app.get("/", tags=["Health"])
def root():
    return {"message": settings.app_name, "version": settings.app_version, "docs": "/docs", "ui": "/app"}


@app.get("/health", tags=["Health"])
def health(db: Session = Depends(get_db)):
    stats = get_platform_stats(db)
    return {
        "status": "ok",
        "version": settings.app_version,
        "features": {
            "anthropic_agent": bool(settings.anthropic_api_key),
            "local_mode": True,
            "human_approval": True,
            "tool_calling": True,
            "persistent_history": True,
            "workflow_templates": True,
        },
        "analytics": stats,
    }


@app.get("/stats", tags=["Health"])
def stats(db: Session = Depends(get_db)):
    return get_platform_stats(db)


# --- Tools ---

@app.get("/tools", tags=["Tools"])
def list_tools_endpoint():
    return [
        {
            "name": name,
            "description": info["description"],
            "requires_approval": info["requires_approval"],
            "category": info.get("category", "general"),
            "parameters": info["input_schema"],
        }
        for name, info in TOOL_REGISTRY.items()
    ]


# --- Templates ---

@app.get("/templates", tags=["Templates"])
def list_workflow_templates(db: Session = Depends(get_db)):
    templates = list_templates(db)
    return [
        {
            "name": t.name,
            "description": t.description,
            "default_goal": t.default_goal,
            "require_approval_for": t.require_approval_for,
            "tags": t.tags,
            "use_count": t.use_count,
        }
        for t in templates
    ]


# --- Runs ---

@app.post("/runs", response_model=AgentRun, tags=["Runs"])
async def start_run(
    req: StartWorkflowRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    run = AgentRun(
        workflow_name=req.workflow_name,
        goal=req.goal,
        status=SchemaRunStatus.running,
        created_at=_now(),
        updated_at=_now(),
    )
    store_run(run)
    create_run_record(
        db, run.run_id, req.workflow_name, req.goal,
        require_approval_for=req.require_approval_for,
    )
    if req.workflow_name:
        t = get_template(db, req.workflow_name)
        if t:
            increment_template_use(db, req.workflow_name)

    background_tasks.add_task(
        _run_and_persist,
        run,
        req.require_approval_for,
        db,
    )
    return run


async def _run_and_persist(
    run: AgentRun,
    require_approval_for: list[str],
    db: Session,
) -> None:
    t0 = time.monotonic()
    try:
        await run_agent_async(run, require_approval_for)
    finally:
        elapsed = round((time.monotonic() - t0) * 1000, 2)
        # Persist final state to DB
        try:
            fresh_db = next(get_db())
            update_run_record(
                fresh_db, run.run_id,
                status=RunStatus(run.status),
                final_answer=run.final_answer,
                step_count=len(run.steps),
                tool_calls=[s.tool_name for s in run.steps],
                total_time_ms=elapsed,
            )
            fresh_db.close()
        except Exception:
            pass


@app.get("/runs", response_model=list[AgentRun], tags=["Runs"])
def get_runs(
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    runs = list_runs()
    if status:
        runs = [r for r in runs if r.status == status]
    return runs[:limit]


@app.get("/runs/{run_id}", response_model=AgentRun, tags=["Runs"])
def get_run_detail(run_id: str):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.get("/runs/history/all", tags=["Runs"])
def run_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    records, total = list_run_records(db, skip=skip, limit=limit)
    return {
        "total": total, "skip": skip, "limit": limit,
        "items": [
            {
                "run_id": r.run_id,
                "workflow_name": r.workflow_name,
                "goal": r.goal[:100],
                "status": r.status,
                "step_count": r.step_count,
                "tool_calls": r.tool_calls,
                "total_time_ms": r.total_time_ms,
                "created_at": r.created_at,
            }
            for r in records
        ],
    }


@app.post("/runs/{run_id}/steps/{step_id}/approve", tags=["Runs"])
def approve_step(run_id: str, step_id: str, req: ApprovalRequest):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    step = next((s for s in run.steps if s.step_id == step_id), None)
    if not step:
        raise HTTPException(status_code=404, detail="Step not found")
    if step.status != SchemaStepStatus.awaiting_approval:
        raise HTTPException(status_code=400, detail=f"Step not awaiting approval (status: {step.status})")
    resolved = resolve_approval(run_id, step_id, req.approved)
    return {
        "action": "approved" if req.approved else "rejected",
        "run_id": run_id,
        "step_id": step_id,
        "tool": step.tool_name,
        "resolved": resolved,
        "reason": req.reason,
    }


@app.delete("/runs/{run_id}", tags=["Runs"])
def cancel_run(run_id: str, db: Session = Depends(get_db)):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    run.status = SchemaRunStatus.cancelled
    store_run(run)
    update_run_record(db, run_id, status=RunStatus.cancelled)
    delete_run(run_id)
    return {"message": f"Run {run_id} cancelled"}
