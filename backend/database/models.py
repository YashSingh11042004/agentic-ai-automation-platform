from datetime import datetime, timezone
from sqlalchemy import JSON, Column, DateTime, Enum, Float, Integer, String, Text, Boolean
from sqlalchemy.orm import DeclarativeBase
import enum


class Base(DeclarativeBase):
    pass


class RunStatus(str, enum.Enum):
    running = "running"
    awaiting_approval = "awaiting_approval"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class StepStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    awaiting_approval = "awaiting_approval"
    approved = "approved"
    rejected = "rejected"
    completed = "completed"
    failed = "failed"


class AgentRunRecord(Base):
    __tablename__ = "agent_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(64), unique=True, index=True, nullable=False)
    workflow_name = Column(String(256), nullable=False)
    goal = Column(Text, nullable=False)
    status = Column(Enum(RunStatus), default=RunStatus.running, index=True)
    final_answer = Column(Text, nullable=True)
    step_count = Column(Integer, default=0)
    tool_calls = Column(JSON, default=list)
    require_approval_for = Column(JSON, default=list)
    total_time_ms = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class AgentStepRecord(Base):
    __tablename__ = "agent_steps"

    id = Column(Integer, primary_key=True, index=True)
    step_id = Column(String(64), unique=True, index=True, nullable=False)
    run_id = Column(String(64), nullable=False, index=True)
    step_number = Column(Integer, default=0)
    tool_name = Column(String(128), nullable=False, index=True)
    tool_input = Column(JSON, default=dict)
    tool_output = Column(JSON, nullable=True)
    status = Column(Enum(StepStatus), default=StepStatus.pending)
    requires_approval = Column(Boolean, default=False)
    execution_time_ms = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    completed_at = Column(DateTime, nullable=True)


class WorkflowTemplate(Base):
    __tablename__ = "workflow_templates"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(256), unique=True, index=True, nullable=False)
    description = Column(Text, nullable=True)
    default_goal = Column(Text, nullable=True)
    require_approval_for = Column(JSON, default=list)
    tags = Column(JSON, default=list)
    use_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ToolUsageLog(Base):
    __tablename__ = "tool_usage_logs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(64), nullable=False, index=True)
    tool_name = Column(String(128), nullable=False, index=True)
    was_approved = Column(Boolean, nullable=True)
    was_rejected = Column(Boolean, nullable=True)
    execution_time_ms = Column(Float, nullable=True)
    succeeded = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
