# Agentic AI Automation Platform

[![CI](https://github.com/YashSingh11042004/agentic-ai-automation-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/YashSingh11042004/agentic-ai-automation-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-D97757?logo=anthropic&logoColor=white)

An AI agent platform where Claude autonomously selects and executes tools to accomplish goals, with **human-in-the-loop approval** for sensitive operations and a live, step-by-step execution log.

## Why this project
Autonomous agents are only useful in production if you can see what they do and stop them before they do something irreversible. This project treats **approval gates, observability and bounded execution** as first-class features, not afterthoughts.

## Features
- **Agent workflows** — Claude reasons through multi-step tasks and picks tools itself
- **Tool calling** — 10 built-in tools: `web_search`, `calculator`, `summarize_text`, `extract_keywords`, `translate_text`, `read_data`, `analyze_data`, `send_email`, `write_file`, `schedule_task`
- **Human approval gates** — configurable per tool; pending steps auto-reject after a timeout
- **Live execution logs** — every thought, tool call and observation is recorded and polled by the UI
- **Bounded execution** — `MAX_AGENT_STEPS` caps tool calls per run
- **Local mode** — runs with no API key via a rule-based fallback agent
- **Persistence** — runs and steps stored through SQLAlchemy models

## Architecture
```mermaid
flowchart LR
    U[User goal] --> A[Agent loop<br/>Claude]
    A -->|tool call| G{Approval gate}
    G -->|approved or not required| T[Tool executor]
    G -->|rejected / timeout| A
    T -->|observation| A
    A --> F[Final answer]
    A -.-> L[(Execution log<br/>SQLite)]
    T -.-> L
    L -.-> UI[Web UI<br/>live polling]
```

## Polyglot components
The FastAPI backend is the core; optional sidecars show where other languages fit:

| Component | Language | Purpose |
|---|---|---|
| `backend/` | Python (FastAPI) | Agent loop, tools, workflow engine, REST API |
| `go/scheduler/` | Go | Interval-based workflow scheduler that fires `POST /runs`, with retries and backoff |
| `rust/tool_runner/` | Rust | Safe calculator and keyword extraction CLI for tool execution |
| `typescript/` | TypeScript | Typed API client for the platform |

## Quick start
```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # optional: add ANTHROPIC_API_KEY for the real agent
uvicorn main:app --reload
```
Open http://localhost:8000/app, set a goal, choose which tools need approval and launch the agent. API docs are at http://localhost:8000/docs.

## Built-in tools
| Tool | Approval required | Description |
|------|------------------|-------------|
| `web_search` | No | Search the web (simulated) |
| `calculator` | No | Evaluate math expressions |
| `summarize_text` | No | Condense text to key points |
| `extract_keywords` | No | Extract key topics and terms from text |
| `translate_text` | No | Detect language and translate text (simulated) |
| `read_data` | No | Read structured data |
| `analyze_data` | No | Run statistical analysis on a data source |
| `send_email` | Yes (default) | Send emails (simulated) |
| `write_file` | Yes (default) | Write files (simulated) |
| `schedule_task` | Yes (default) | Schedule a future task or reminder |

## API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status |
| GET | `/tools` | List available tools |
| POST | `/runs` | Start a new agent run |
| GET | `/runs` | List all runs |
| GET | `/runs/{id}` | Run detail + steps |
| POST | `/runs/{id}/steps/{sid}/approve` | Approve or reject a step |
| DELETE | `/runs/{id}` | Cancel and delete a run |

## Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Enables the real Claude agent |
| `MAX_AGENT_STEPS` | 20 | Max tool calls per run |
| `HUMAN_APPROVAL_TIMEOUT_SECONDS` | 300 | Seconds before a pending approval is auto-rejected |

## Tests
```bash
pip install -r backend/requirements.txt
pytest -q tests
```
CI runs the suite on every push and pull request.

## Roadmap
- [ ] Real integrations for email / search tools behind the approval gate
- [ ] Streaming (SSE) execution logs instead of polling
- [ ] Per-user auth and audit export

## License
[MIT](LICENSE)

## Extended modules
The following standalone, offline-testable packages extend the platform. They are covered by tests in `tests/` and are not yet wired into the FastAPI routes.

| Package | Purpose |
|---|---|
| `backend/planning` | Task DAG with cycle detection, async executor with retries, backoff, timeouts and budgets, rule-based planner |
| `backend/memory` | Episodic memory with BM25 retrieval and TTL, token-bounded working memory, extractive summarizer |
| `backend/policies` | Declarative approval rules (fail-closed by default), per-tool rate limiting, hash-chained audit log |
| `backend/tools_ext` | JSON Schema validation, safe arithmetic evaluator, tool registry in Anthropic tool format |
| `backend/observability` | Typed event models, Prometheus-format metrics, tracing spans, token cost estimation |
| `backend/evaluation` | Scenario harness, scorers, Markdown and JSON reports, baseline regression detection |
| `backend/integrations` | HMAC-signed webhooks with retries, 5-field cron scheduler, notification templates |
| `backend/cli` | `python -m backend.cli` with `eval`, `cost`, `cron-next` and `validate-scenarios` commands |

Run them with: `python -m pytest -q tests/test_planning.py tests/test_memory.py tests/test_policies.py tests/test_tools_ext.py tests/test_observability.py tests/test_evaluation.py tests/test_integrations.py tests/test_cli.py`
