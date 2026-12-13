/**
 * Enterprise Agentic AI Automation Platform — TypeScript Client
 *
 * Usage:
 *   const agent = new AgentClient({ baseUrl: 'http://localhost:8000' });
 *   const run = await agent.startRun({ workflow_name: 'research', goal: 'Summarize AI trends' });
 *   const result = await agent.pollUntilDone(run.run_id);
 */

import {
  AgentRun,
  AgentStep,
  ApprovalRequest,
  HealthResponse,
  PaginatedResponse,
  PlatformStats,
  RunStartResponse,
  RunStatus,
  StartRunRequest,
  ToolDefinition,
  ToolExecuteRequest,
  ToolExecuteResponse,
  WorkflowTemplate,
} from "./types.js";

export interface AgentClientConfig {
  baseUrl: string;
  timeoutMs?: number;
  pollIntervalMs?: number;
}

export class AgentApiError extends Error {
  constructor(public readonly status: number, public readonly detail: string) {
    super(`Agent API ${status}: ${detail}`);
    this.name = "AgentApiError";
  }
}

export class AgentClient {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly pollIntervalMs: number;

  constructor(config: AgentClientConfig) {
    this.baseUrl = config.baseUrl.replace(/\/$/, "");
    this.timeoutMs = config.timeoutMs ?? 60_000;
    this.pollIntervalMs = config.pollIntervalMs ?? 2_000;
  }

  private async fetch<T>(method: string, path: string, body?: unknown): Promise<T> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    try {
      const resp = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers: { "Content-Type": "application/json" },
        body: body != null ? JSON.stringify(body) : undefined,
        signal: ctrl.signal,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new AgentApiError(resp.status, err.detail ?? resp.statusText);
      }
      return resp.json() as Promise<T>;
    } finally {
      clearTimeout(timer);
    }
  }

  // ── Platform ──────────────────────────────────────────────────────

  health(): Promise<HealthResponse> {
    return this.fetch<HealthResponse>("GET", "/health");
  }

  stats(): Promise<PlatformStats> {
    return this.fetch<PlatformStats>("GET", "/stats");
  }

  // ── Tools ─────────────────────────────────────────────────────────

  listTools(): Promise<ToolDefinition[]> {
    return this.fetch<ToolDefinition[]>("GET", "/tools");
  }

  executeTool(req: ToolExecuteRequest): Promise<ToolExecuteResponse> {
    return this.fetch<ToolExecuteResponse>("POST", "/tools/execute", req);
  }

  // ── Workflow templates ─────────────────────────────────────────────

  listTemplates(): Promise<WorkflowTemplate[]> {
    return this.fetch<WorkflowTemplate[]>("GET", "/templates");
  }

  getTemplate(name: string): Promise<WorkflowTemplate> {
    return this.fetch<WorkflowTemplate>("GET", `/templates/${encodeURIComponent(name)}`);
  }

  // ── Agent runs ────────────────────────────────────────────────────

  startRun(req: StartRunRequest): Promise<RunStartResponse> {
    return this.fetch<RunStartResponse>("POST", "/runs", req);
  }

  getRun(runId: string): Promise<AgentRun> {
    return this.fetch<AgentRun>("GET", `/runs/${runId}`);
  }

  cancelRun(runId: string): Promise<{ message: string }> {
    return this.fetch<{ message: string }>("DELETE", `/runs/${runId}`);
  }

  listRuns(params?: {
    status?: RunStatus;
    skip?: number;
    limit?: number;
  }): Promise<PaginatedResponse<AgentRun>> {
    const qs = new URLSearchParams();
    if (params?.status) qs.set("status", params.status);
    if (params?.skip !== undefined) qs.set("skip", String(params.skip));
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    return this.fetch<PaginatedResponse<AgentRun>>("GET", `/runs?${qs}`);
  }

  getRunSteps(runId: string): Promise<AgentStep[]> {
    return this.fetch<AgentStep[]>("GET", `/runs/${runId}/steps`);
  }

  allRunHistory(params?: { skip?: number; limit?: number }): Promise<PaginatedResponse<AgentRun>> {
    const qs = new URLSearchParams();
    if (params?.skip !== undefined) qs.set("skip", String(params.skip));
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    return this.fetch<PaginatedResponse<AgentRun>>("GET", `/runs/history/all?${qs}`);
  }

  // ── Approvals ─────────────────────────────────────────────────────

  listPendingApprovals(): Promise<ApprovalRequest[]> {
    return this.fetch<ApprovalRequest[]>("GET", "/approvals");
  }

  approveStep(runId: string, stepId: string): Promise<{ message: string }> {
    return this.fetch<{ message: string }>("POST", `/approvals/${runId}/${stepId}/approve`, {});
  }

  rejectStep(runId: string, stepId: string): Promise<{ message: string }> {
    return this.fetch<{ message: string }>("POST", `/approvals/${runId}/${stepId}/reject`, {});
  }

  // ── Convenience helpers ───────────────────────────────────────────

  /** Poll a run until it reaches a terminal state (completed/failed/cancelled). */
  async pollUntilDone(
    runId: string,
    opts?: { maxWaitMs?: number; onStatusChange?: (status: RunStatus) => void }
  ): Promise<AgentRun> {
    const maxWait = opts?.maxWaitMs ?? 300_000;
    const deadline = Date.now() + maxWait;
    let lastStatus: RunStatus | undefined;

    while (Date.now() < deadline) {
      const run = await this.getRun(runId);
      if (run.status !== lastStatus) {
        opts?.onStatusChange?.(run.status);
        lastStatus = run.status;
      }
      if (["completed", "failed", "cancelled"].includes(run.status)) {
        return run;
      }
      await new Promise((r) => setTimeout(r, this.pollIntervalMs));
    }
    throw new Error(`Run ${runId} did not complete within ${maxWait}ms`);
  }

  /** Start a run and wait for it to finish. */
  async runWorkflow(
    req: StartRunRequest,
    opts?: { maxWaitMs?: number; onStatusChange?: (status: RunStatus) => void }
  ): Promise<AgentRun> {
    const { run_id } = await this.startRun(req);
    return this.pollUntilDone(run_id, opts);
  }
}

export function createAgentClient(baseUrl: string): AgentClient {
  return new AgentClient({ baseUrl });
}
