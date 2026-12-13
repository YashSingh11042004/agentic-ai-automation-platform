from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy import func
from database.models import (
    AgentRunRecord, AgentStepRecord, WorkflowTemplate, ToolUsageLog, RunStatus, StepStatus
)


# --- Runs ---

def create_run_record(
    db: Session,
    run_id: str,
    workflow_name: str,
    goal: str,
    require_approval_for: list,
) -> AgentRunRecord:
    record = AgentRunRecord(
        run_id=run_id,
        workflow_name=workflow_name,
        goal=goal,
        require_approval_for=require_approval_for,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_run_record(
    db: Session,
    run_id: str,
    *,
    status: Optional[RunStatus] = None,
    final_answer: Optional[str] = None,
    step_count: Optional[int] = None,
    tool_calls: Optional[list] = None,
    total_time_ms: Optional[float] = None,
    error_message: Optional[str] = None,
) -> Optional[AgentRunRecord]:
    record = db.query(AgentRunRecord).filter(AgentRunRecord.run_id == run_id).first()
    if not record:
        return None
    if status is not None:
        record.status = status
    if final_answer is not None:
        record.final_answer = final_answer
    if step_count is not None:
        record.step_count = step_count
    if tool_calls is not None:
        record.tool_calls = tool_calls
    if total_time_ms is not None:
        record.total_time_ms = total_time_ms
    if error_message is not None:
        record.error_message = error_message
    record.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(record)
    return record


def list_run_records(
    db: Session,
    status: Optional[RunStatus] = None,
    skip: int = 0,
    limit: int = 50,
) -> tuple[list[AgentRunRecord], int]:
    query = db.query(AgentRunRecord)
    if status:
        query = query.filter(AgentRunRecord.status == status)
    total = query.count()
    items = query.order_by(AgentRunRecord.created_at.desc()).offset(skip).limit(limit).all()
    return items, total


def get_run_record(db: Session, run_id: str) -> Optional[AgentRunRecord]:
    return db.query(AgentRunRecord).filter(AgentRunRecord.run_id == run_id).first()


# --- Steps ---

def create_step_record(
    db: Session,
    step_id: str,
    run_id: str,
    step_number: int,
    tool_name: str,
    tool_input: dict,
    requires_approval: bool,
) -> AgentStepRecord:
    step = AgentStepRecord(
        step_id=step_id,
        run_id=run_id,
        step_number=step_number,
        tool_name=tool_name,
        tool_input=tool_input,
        requires_approval=requires_approval,
        status=StepStatus.awaiting_approval if requires_approval else StepStatus.running,
    )
    db.add(step)
    db.commit()
    db.refresh(step)
    return step


def complete_step_record(
    db: Session,
    step_id: str,
    *,
    tool_output: Optional[dict] = None,
    status: StepStatus = StepStatus.completed,
    execution_time_ms: Optional[float] = None,
    error_message: Optional[str] = None,
) -> Optional[AgentStepRecord]:
    step = db.query(AgentStepRecord).filter(AgentStepRecord.step_id == step_id).first()
    if not step:
        return None
    step.tool_output = tool_output
    step.status = status
    step.execution_time_ms = execution_time_ms
    step.error_message = error_message
    step.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(step)
    return step


def list_steps_for_run(db: Session, run_id: str) -> list[AgentStepRecord]:
    return (
        db.query(AgentStepRecord)
        .filter(AgentStepRecord.run_id == run_id)
        .order_by(AgentStepRecord.step_number)
        .all()
    )


# --- Templates ---

def seed_default_templates(db: Session) -> None:
    defaults = [
        {
            "name": "Research & Report",
            "description": "Search the web, analyze findings, and produce a structured report",
            "default_goal": "Research the topic and produce a comprehensive summary with key insights",
            "require_approval_for": [],
            "tags": ["research", "analysis"],
        },
        {
            "name": "Data Analysis",
            "description": "Read data, compute statistics, and summarize findings",
            "default_goal": "Read the dataset, calculate key metrics, and summarize the results",
            "require_approval_for": [],
            "tags": ["data", "analysis"],
        },
        {
            "name": "Email Campaign",
            "description": "Draft and send targeted emails with human approval",
            "default_goal": "Draft a professional email and send it after human review",
            "require_approval_for": ["send_email"],
            "tags": ["email", "communication"],
        },
        {
            "name": "File Operations",
            "description": "Process data and write results to files with human approval",
            "default_goal": "Process the input data and write the output to a file",
            "require_approval_for": ["write_file"],
            "tags": ["files", "automation"],
        },
    ]
    for t in defaults:
        existing = db.query(WorkflowTemplate).filter(WorkflowTemplate.name == t["name"]).first()
        if not existing:
            db.add(WorkflowTemplate(**t))
    db.commit()


def list_templates(db: Session) -> list[WorkflowTemplate]:
    return db.query(WorkflowTemplate).order_by(WorkflowTemplate.name).all()


def get_template(db: Session, name: str) -> Optional[WorkflowTemplate]:
    return db.query(WorkflowTemplate).filter(WorkflowTemplate.name == name).first()


def increment_template_use(db: Session, name: str) -> None:
    t = db.query(WorkflowTemplate).filter(WorkflowTemplate.name == name).first()
    if t:
        t.use_count += 1
        db.commit()


# --- Analytics ---

def get_platform_stats(db: Session) -> dict:
    total_runs = db.query(func.count(AgentRunRecord.id)).scalar() or 0
    completed = db.query(func.count(AgentRunRecord.id)).filter(
        AgentRunRecord.status == RunStatus.completed
    ).scalar() or 0
    failed = db.query(func.count(AgentRunRecord.id)).filter(
        AgentRunRecord.status == RunStatus.failed
    ).scalar() or 0
    total_steps = db.query(func.count(AgentStepRecord.id)).scalar() or 0
    avg_time = db.query(func.avg(AgentRunRecord.total_time_ms)).scalar()

    tool_counts = (
        db.query(AgentStepRecord.tool_name, func.count(AgentStepRecord.id))
        .group_by(AgentStepRecord.tool_name)
        .order_by(func.count(AgentStepRecord.id).desc())
        .limit(5)
        .all()
    )

    return {
        "total_runs": total_runs,
        "completed_runs": completed,
        "failed_runs": failed,
        "success_rate": round(completed / max(total_runs, 1) * 100, 1),
        "total_tool_calls": total_steps,
        "avg_run_time_ms": round(avg_time or 0, 2),
        "top_tools": [{"tool": r[0], "calls": r[1]} for r in tool_counts],
    }
