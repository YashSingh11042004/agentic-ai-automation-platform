"""Tool registry with 10 built-in tools for agent automation."""
import json
import math
import re
import time
from typing import Any


TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "web_search": {
        "description": "Search the web for information on any topic",
        "requires_approval": False,
        "category": "research",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "default": 3, "description": "Maximum number of results"},
            },
            "required": ["query"],
        },
    },
    "calculator": {
        "description": "Evaluate mathematical expressions safely",
        "requires_approval": False,
        "category": "computation",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Mathematical expression"},
            },
            "required": ["expression"],
        },
    },
    "summarize_text": {
        "description": "Condense long text into key points",
        "requires_approval": False,
        "category": "text",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to summarize"},
                "max_sentences": {"type": "integer", "default": 3},
                "style": {"type": "string", "enum": ["bullet", "paragraph"], "default": "paragraph"},
            },
            "required": ["text"],
        },
    },
    "extract_keywords": {
        "description": "Extract key topics and terms from text",
        "requires_approval": False,
        "category": "text",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to analyze"},
                "top_n": {"type": "integer", "default": 10},
            },
            "required": ["text"],
        },
    },
    "translate_text": {
        "description": "Detect language and translate text (simulated)",
        "requires_approval": False,
        "category": "text",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "target_language": {"type": "string", "description": "e.g. Spanish, French, Hindi"},
            },
            "required": ["text", "target_language"],
        },
    },
    "read_data": {
        "description": "Read and parse structured data from a named source",
        "requires_approval": False,
        "category": "data",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Data source identifier"},
                "format": {"type": "string", "enum": ["json", "csv", "text"], "default": "text"},
                "filters": {"type": "object", "default": {}},
            },
            "required": ["source"],
        },
    },
    "analyze_data": {
        "description": "Run statistical analysis on a data source",
        "requires_approval": False,
        "category": "data",
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Data source to analyze"},
                "metrics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["count", "mean", "min", "max"],
                },
            },
            "required": ["source"],
        },
    },
    "send_email": {
        "description": "Send an email — REQUIRES human approval before execution",
        "requires_approval": True,
        "category": "communication",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "cc": {"type": "string", "description": "CC recipients (optional)"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body (plain text or HTML)"},
                "priority": {"type": "string", "enum": ["normal", "high", "low"], "default": "normal"},
            },
            "required": ["to", "subject", "body"],
        },
    },
    "write_file": {
        "description": "Write content to a file — REQUIRES human approval before execution",
        "requires_approval": True,
        "category": "filesystem",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Output filename"},
                "content": {"type": "string", "description": "File content"},
                "format": {"type": "string", "enum": ["text", "json", "csv", "markdown"], "default": "text"},
                "append": {"type": "boolean", "default": False, "description": "Append to existing file"},
            },
            "required": ["filename", "content"],
        },
    },
    "schedule_task": {
        "description": "Schedule a future task or reminder — REQUIRES human approval",
        "requires_approval": True,
        "category": "scheduling",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_name": {"type": "string"},
                "description": {"type": "string"},
                "scheduled_at": {"type": "string", "description": "ISO datetime or relative time (e.g. 'in 1 hour')"},
                "notify_email": {"type": "string"},
            },
            "required": ["task_name", "scheduled_at"],
        },
    },
}


def execute_tool(tool_name: str, tool_input: dict[str, Any]) -> Any:
    """Execute a registered tool and return its output."""

    if tool_name == "web_search":
        query = tool_input.get("query", "")
        max_r = tool_input.get("max_results", 3)
        return {
            "query": query,
            "result_count": min(max_r, 3),
            "results": [
                {"rank": i + 1, "title": f"Result {i + 1}: {query}", "snippet": f"Detailed information about {query} from source {i + 1}. This would contain real web content in production.", "url": f"https://example.com/result-{i + 1}"}
                for i in range(min(max_r, 3))
            ],
        }

    if tool_name == "calculator":
        expr = tool_input.get("expression", "")
        safe = re.sub(r"[^0-9+\-*/().% ]", "", expr)
        try:
            result = eval(safe, {"__builtins__": {}}, {"math": math})  # noqa: S307
            return {"expression": expr, "result": result, "type": type(result).__name__}
        except Exception as e:
            return {"expression": expr, "error": str(e)}

    if tool_name == "summarize_text":
        text = tool_input.get("text", "")
        max_s = tool_input.get("max_sentences", 3)
        style = tool_input.get("style", "paragraph")
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        selected = [s for s in sentences if s][:max_s]
        if style == "bullet":
            summary = "\n".join(f"• {s}" for s in selected)
        else:
            summary = " ".join(selected)
        return {"summary": summary, "original_chars": len(text), "summary_chars": len(summary), "compression_ratio": round(len(summary) / max(len(text), 1), 2)}

    if tool_name == "extract_keywords":
        text = tool_input.get("text", "")
        top_n = tool_input.get("top_n", 10)
        from collections import Counter
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "with", "by", "and", "or", "but", "not", "this", "that", "it"}
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        filtered = [w for w in words if w not in stopwords]
        counts = Counter(filtered).most_common(top_n)
        return {"keywords": [{"word": w, "count": c} for w, c in counts], "total_words": len(words)}

    if tool_name == "translate_text":
        return {
            "original": tool_input.get("text", "")[:100],
            "target_language": tool_input.get("target_language", ""),
            "translated": f"[Translated to {tool_input.get('target_language', '')}: {tool_input.get('text', '')[:80]}]",
            "note": "Simulated translation — integrate DeepL/Google Translate in production",
        }

    if tool_name == "read_data":
        source = tool_input.get("source", "")
        fmt = tool_input.get("format", "text")
        return {
            "source": source, "format": fmt,
            "row_count": 42, "col_count": 7,
            "preview": f"Sample data from '{source}' in {fmt} format with 42 records and 7 fields.",
            "schema": {"id": "integer", "name": "string", "value": "float", "date": "datetime"},
        }

    if tool_name == "analyze_data":
        source = tool_input.get("source", "")
        metrics = tool_input.get("metrics", ["count", "mean", "min", "max"])
        result = {"source": source, "analysis": {}}
        if "count" in metrics:
            result["analysis"]["count"] = 42
        if "mean" in metrics:
            result["analysis"]["mean"] = 157.34
        if "min" in metrics:
            result["analysis"]["min"] = 12.5
        if "max" in metrics:
            result["analysis"]["max"] = 998.1
        if "std" in metrics:
            result["analysis"]["std"] = 73.21
        result["analysis"]["null_count"] = 2
        return result

    if tool_name == "send_email":
        return {
            "status": "sent",
            "to": tool_input.get("to"),
            "cc": tool_input.get("cc"),
            "subject": tool_input.get("subject"),
            "priority": tool_input.get("priority", "normal"),
            "message_id": f"msg_{int(time.time())}",
            "timestamp": str(time.time()),
            "note": "Email sent (simulated)",
        }

    if tool_name == "write_file":
        content = tool_input.get("content", "")
        return {
            "status": "written",
            "filename": tool_input.get("filename"),
            "format": tool_input.get("format", "text"),
            "bytes_written": len(content),
            "append_mode": tool_input.get("append", False),
            "note": "File write simulated — integrate real filesystem in production",
        }

    if tool_name == "schedule_task":
        return {
            "status": "scheduled",
            "task_id": f"task_{int(time.time())}",
            "task_name": tool_input.get("task_name"),
            "scheduled_at": tool_input.get("scheduled_at"),
            "notify_email": tool_input.get("notify_email"),
            "note": "Task scheduled (simulated)",
        }

    return {"error": f"Unknown tool: {tool_name}", "available_tools": list(TOOL_REGISTRY.keys())}


def tool_requires_approval(tool_name: str, override_list: list[str] | None = None) -> bool:
    if override_list and tool_name in override_list:
        return True
    return TOOL_REGISTRY.get(tool_name, {}).get("requires_approval", False)


def get_anthropic_tools() -> list[dict[str, Any]]:
    return [
        {"name": n, "description": i["description"], "input_schema": i["input_schema"]}
        for n, i in TOOL_REGISTRY.items()
    ]
