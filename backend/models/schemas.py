from __future__ import annotations
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field
import uuid


class StepStatus(str, Enum):
    pending = "pending"
    running = "running"
    awaiting_approval = "awaiting_approval"
    approved = "approved"
    rejected = "rejected"
    completed = "completed"
    failed = "failed"


class RunStatus(str, Enum):
    running = "running"
    awaiting_approval = "awaiting_approval"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class ExecutionStep(BaseModel):
    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: Optional[Any] = None
    status: StepStatus = StepStatus.pending
    requires_approval: bool = False
    error: Optional[str] = None
    timestamp: Optional[str] = None


class AgentRun(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    workflow_name: str
    goal: str
    status: RunStatus = RunStatus.running
    steps: list[ExecutionStep] = []
    final_answer: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class StartWorkflowRequest(BaseModel):
    workflow_name: str
    goal: str
    require_approval_for: list[str] = []


class ApprovalRequest(BaseModel):
    approved: bool
    reason: Optional[str] = None


class ToolDefinition(BaseModel):
    name: str
    description: str
    requires_approval: bool
    parameters: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    version: str
    features: dict[str, bool]
