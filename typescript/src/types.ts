/** Type definitions for Agentic AI Automation Platform API */

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  features: {
    local_tools: string[];
    approval_tools: string[];
    workflow_templates: boolean;
    run_history: boolean;
    tool_categories: string[];
  };
  stats: PlatformStats;
}

export interface PlatformStats {
  total_runs: number;
  completed_runs: number;
  failed_runs: number;
  success_rate: number;
  total_tool_calls: number;
  top_tools: Array<{ tool: string; count: number }>;
}

// ───── Tool types ─────

export interface ToolDefinition {
  name: string;
  description: string;
  category: "computation" | "research" | "communication" | "file_ops" | "analysis";
  requires_approval: boolean;
  input_schema: Record<string, unknown>;
}

export interface ToolExecuteRequest {
  tool_name: string;
  tool_input: Record<string, unknown>;
}

export interface ToolExecuteResponse {
  tool_name: string;
  output: unknown;
  execution_time_ms: number;
}

// ───── Workflow templates ─────

export interface WorkflowTemplate {
  id: number;
  name: string;
  description: string;
  default_goal: string;
  require_approval_for: string[];
  tags: string[];
  use_count: number;
}

// ───── Agent runs ─────

export type RunStatus =
  | "pending"
  | "running"
  | "awaiting_approval"
  | "completed"
  | "failed"
  | "cancelled";

export interface StartRunRequest {
  workflow_name: string;
  goal: string;
  require_approval_for?: string[];
}

export interface AgentRun {
  run_id: string;
  workflow_name: string;
  goal: string;
  status: RunStatus;
  final_answer?: string;
  step_count: number;
  total_time_ms?: number;
  require_approval_for: string[];
  created_at: string;
  updated_at: string;
}

export interface AgentStep {
  step_id: string;
  run_id: string;
  step_number: number;
  tool_name: string;
  tool_input: Record<string, unknown>;
  tool_output?: unknown;
  requires_approval: boolean;
  execution_time_ms?: number;
  created_at: string;
}

export interface RunStartResponse {
  run_id: string;
  status: RunStatus;
  message: string;
}

export interface PaginatedResponse<T> {
  total: number;
  skip: number;
  limit: number;
  items: T[];
}

export interface ApprovalRequest {
  step_id: string;
  run_id: string;
  tool_name: string;
  tool_input: Record<string, unknown>;
  created_at: string;
}
