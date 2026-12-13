"""Built-in tools available to agents."""
import json
import math
import re
from typing import Any


TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "web_search": {
        "description": "Simulate a web search query and return mock results",
        "requires_approval": False,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
    },
    "calculator": {
        "description": "Evaluate a mathematical expression",
        "requires_approval": False,
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression to evaluate"},
            },
            "required": ["expression"],
        },
    },
    "summarize_text": {
        "description": "Summarize a block of text",
        "requires_approval": False,
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to summarize"},
                "max_sentences": {"type": "integer", "default": 3},
            },
            "required": ["text"],
        },
    },
    "send_email": {
        "description": "Send an email (simulated) — requires human approval",
        "requires_approval": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body"},
            },
            "required": ["to", "subject", "body"],
        },
    },
    "write_file": {
        "description": "Write content to a file (simulated) — requires human approval",
        "requires_approval": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["filename", "content"],
        },
    },
    "read_data": {
        "description": "Read and parse structured data from a source",
        "requires_approval": False,
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Data source identifier"},
                "format": {"type": "string", "enum": ["json", "csv", "text"], "default": "text"},
            },
            "required": ["source"],
        },
    },
}


def execute_tool(tool_name: str, tool_input: dict[str, Any]) -> Any:
    """Execute a tool and return its result."""
    if tool_name == "web_search":
        query = tool_input.get("query", "")
        return {
            "results": [
                {"title": f"Result 1 for: {query}", "snippet": f"This is a simulated search result about {query}. In a real deployment, this would call a search API."},
                {"title": f"Result 2 for: {query}", "snippet": f"Another relevant result about {query} with additional context."},
                {"title": f"Result 3 for: {query}", "snippet": f"A third perspective on {query} from a different source."},
            ],
            "query": query,
        }

    if tool_name == "calculator":
        expr = tool_input.get("expression", "")
        # Safe evaluation - only allow math operations
        safe_expr = re.sub(r"[^0-9+\-*/().% ]", "", expr)
        try:
            result = eval(safe_expr, {"__builtins__": {}}, {"math": math})  # noqa: S307
            return {"expression": expr, "result": result}
        except Exception as e:
            return {"expression": expr, "error": str(e)}

    if tool_name == "summarize_text":
        text = tool_input.get("text", "")
        max_s = tool_input.get("max_sentences", 3)
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        summary = " ".join(sentences[:max_s])
        return {"summary": summary, "original_length": len(text), "summary_length": len(summary)}

    if tool_name == "send_email":
        return {
            "status": "sent",
            "to": tool_input.get("to"),
            "subject": tool_input.get("subject"),
            "message": "Email sent successfully (simulated)",
        }

    if tool_name == "write_file":
        return {
            "status": "written",
            "filename": tool_input.get("filename"),
            "bytes": len(tool_input.get("content", "")),
            "message": "File written successfully (simulated)",
        }

    if tool_name == "read_data":
        source = tool_input.get("source", "")
        fmt = tool_input.get("format", "text")
        return {
            "source": source,
            "format": fmt,
            "data": f"Simulated data from '{source}' in {fmt} format. Contains 42 records.",
        }

    return {"error": f"Unknown tool: {tool_name}"}


def tool_requires_approval(tool_name: str, override_list: list[str] = []) -> bool:
    if tool_name in override_list:
        return True
    return TOOL_REGISTRY.get(tool_name, {}).get("requires_approval", False)


def get_anthropic_tools() -> list[dict[str, Any]]:
    """Format tools for Anthropic API tool_use."""
    return [
        {
            "name": name,
            "description": info["description"],
            "input_schema": info["input_schema"],
        }
        for name, info in TOOL_REGISTRY.items()
    ]
