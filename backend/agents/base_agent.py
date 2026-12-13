"""Core agentic loop — Claude with tool use."""
import os
from datetime import datetime, timezone
from typing import Any, Callable

from models.schemas import AgentRun, ExecutionStep, RunStatus, StepStatus
from agents.tools import execute_tool, get_anthropic_tools, tool_requires_approval

MAX_STEPS = int(os.environ.get("MAX_AGENT_STEPS", 20))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_agent_local(
    run: AgentRun,
    on_step_update: Callable[[AgentRun], None],
) -> AgentRun:
    """Fallback agent without Anthropic API — demonstrates tool calling with scripted steps."""
    run.steps = []
    steps_plan = [
        ExecutionStep(
            tool_name="web_search",
            tool_input={"query": run.goal},
            requires_approval=False,
            timestamp=_now(),
        ),
        ExecutionStep(
            tool_name="summarize_text",
            tool_input={"text": f"Research findings about: {run.goal}", "max_sentences": 3},
            requires_approval=False,
            timestamp=_now(),
        ),
    ]
    for step in steps_plan:
        step.status = StepStatus.running
        run.steps.append(step)
        on_step_update(run)
        result = execute_tool(step.tool_name, step.tool_input)
        step.tool_output = result
        step.status = StepStatus.completed
        on_step_update(run)

    run.final_answer = f"Completed workflow '{run.workflow_name}' for goal: {run.goal} (local mode — no API key set)"
    run.status = RunStatus.completed
    run.updated_at = _now()
    on_step_update(run)
    return run


def run_agent_anthropic(
    run: AgentRun,
    require_approval_for: list[str],
    on_step_update: Callable[[AgentRun], None],
    on_approval_needed: Callable[[AgentRun, ExecutionStep], bool],
) -> AgentRun:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    tools = get_anthropic_tools()
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"Complete this goal using the available tools: {run.goal}"}
    ]
    system = (
        "You are an intelligent automation agent. Use the available tools to accomplish the user's goal. "
        "Think step by step. When done, provide a clear summary of what you accomplished."
    )

    for _ in range(MAX_STEPS):
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=system,
            tools=tools,
            messages=messages,
        )

        # Collect assistant message content
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Extract final text answer
            for block in response.content:
                if hasattr(block, "text"):
                    run.final_answer = block.text
                    break
            run.status = RunStatus.completed
            run.updated_at = _now()
            on_step_update(run)
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                needs_approval = tool_requires_approval(block.name, require_approval_for)
                step = ExecutionStep(
                    tool_name=block.name,
                    tool_input=block.input,
                    requires_approval=needs_approval,
                    status=StepStatus.awaiting_approval if needs_approval else StepStatus.running,
                    timestamp=_now(),
                )
                run.steps.append(step)
                on_step_update(run)

                if needs_approval:
                    run.status = RunStatus.awaiting_approval
                    on_step_update(run)
                    approved = on_approval_needed(run, step)
                    if not approved:
                        step.status = StepStatus.rejected
                        step.tool_output = {"error": "Rejected by human reviewer"}
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": "Tool execution was rejected by human reviewer.",
                        })
                        run.status = RunStatus.running
                        on_step_update(run)
                        continue
                    step.status = StepStatus.approved
                    run.status = RunStatus.running
                    on_step_update(run)

                step.status = StepStatus.running
                on_step_update(run)
                result = execute_tool(block.name, block.input)
                step.tool_output = result
                step.status = StepStatus.completed
                run.updated_at = _now()
                on_step_update(run)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                })

            messages.append({"role": "user", "content": tool_results})
        else:
            break

    if run.status not in (RunStatus.completed, RunStatus.failed, RunStatus.cancelled):
        run.status = RunStatus.completed
        run.updated_at = _now()
        on_step_update(run)

    return run
