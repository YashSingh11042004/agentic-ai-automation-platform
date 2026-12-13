# Agentic AI Automation Platform

An AI agent platform where Claude autonomously selects and executes tools to accomplish goals, with human-in-the-loop approval for sensitive operations.

## Features

- **AI Agent Workflows** — Claude reasons through multi-step tasks autonomously
- **Tool Calling** — 6 built-in tools: web_search, calculator, summarize_text, send_email, write_file, read_data
- **Human Approval** — configurable per-tool approval gates with real-time UI controls
- **Live Execution Logs** — step-by-step visibility into agent reasoning and tool use
- **Local Mode** — works without an API key (rule-based fallback agent)
- **Professional Web UI** — real-time polling, approve/reject buttons, status badges

## Quick Start

```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # optional: add ANTHROPIC_API_KEY for real AI agent
uvicorn main:app --reload
```

Open http://localhost:8000/app — set a goal, choose which tools need approval, launch the agent.

## How It Works

```
User Goal → Agent (Claude) → Tool Selection → [Human Approval Gate] → Tool Execution
                ↑                                                           ↓
                └─────────────── Observation ───────────────────────────────┘
                                        ↓
                              Final Answer + Execution Log
```

## Built-in Tools

| Tool | Approval Required | Description |
|------|------------------|-------------|
| `web_search` | No | Search the web (simulated) |
| `calculator` | No | Evaluate math expressions |
| `summarize_text` | No | Condense text to key points |
| `send_email` | Yes (default) | Send emails (simulated) |
| `write_file` | Yes (default) | Write files (simulated) |
| `read_data` | No | Read structured data |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status |
| GET | `/tools` | List available tools |
| POST | `/runs` | Start a new agent run |
| GET | `/runs` | List all runs |
| GET | `/runs/{id}` | Get run detail + steps |
| POST | `/runs/{id}/steps/{sid}/approve` | Approve or reject a step |
| DELETE | `/runs/{id}` | Cancel and delete a run |

## Project Structure

```
agentic-ai-automation-platform/
├── backend/
│   ├── main.py                      # FastAPI app
│   ├── requirements.txt
│   ├── agents/
│   │   ├── base_agent.py            # Anthropic agentic loop
│   │   └── tools.py                 # Tool registry & executors
│   ├── workflows/
│   │   └── workflow_engine.py       # Run store + async execution
│   └── models/
│       └── schemas.py               # Pydantic schemas
├── frontend/
│   └── index.html                   # Real-time UI
├── tests/
│   └── test_api.py
├── .env.example
└── .gitignore
```

## Running Tests

```bash
cd backend && pytest ../tests/
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Enables real AI agent (Claude Sonnet) |
| `MAX_AGENT_STEPS` | 20 | Max tool calls per run |
| `HUMAN_APPROVAL_TIMEOUT_SECONDS` | 300 | Seconds before auto-rejecting pending approval |
