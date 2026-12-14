"""Comprehensive test suite for Agentic AI Automation Platform."""
import sys
import os
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_agent_platform.db")

from main import app
from database.session import get_db
from database.models import Base

TEST_DB_URL = "sqlite:///./test_agent_platform.db"
engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db

# Seed templates so template tests pass
_seed_db = TestSession()
from database.crud import seed_default_templates
seed_default_templates(_seed_db)
_seed_db.close()

client = TestClient(app)


# --- Health ---

def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert "features" in d
    assert "analytics" in d


def test_health_features():
    r = client.get("/health")
    f = r.json()["features"]
    assert f["tool_calling"] is True
    assert f["human_approval"] is True
    assert f["local_mode"] is True


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "docs" in r.json()


def test_stats():
    r = client.get("/stats")
    assert r.status_code == 200
    d = r.json()
    assert "total_runs" in d
    assert "total_tool_calls" in d
    assert "success_rate" in d


# --- Tools ---

def test_list_tools():
    r = client.get("/tools")
    assert r.status_code == 200
    tools = r.json()
    assert isinstance(tools, list)
    assert len(tools) >= 10


def test_tools_have_required_fields():
    r = client.get("/tools")
    for t in r.json():
        assert "name" in t
        assert "description" in t
        assert "requires_approval" in t
        assert "category" in t


def test_tools_categories():
    r = client.get("/tools")
    categories = {t["category"] for t in r.json()}
    assert len(categories) >= 3


def test_approval_tools():
    r = client.get("/tools")
    approval_tools = [t for t in r.json() if t["requires_approval"]]
    assert len(approval_tools) >= 3
    names = {t["name"] for t in approval_tools}
    assert "send_email" in names
    assert "write_file" in names


# --- Templates ---

def test_list_templates():
    r = client.get("/templates")
    assert r.status_code == 200
    templates = r.json()
    assert isinstance(templates, list)
    assert len(templates) >= 4


def test_template_fields():
    r = client.get("/templates")
    for t in r.json():
        assert "name" in t
        assert "description" in t
        assert "require_approval_for" in t
        assert isinstance(t["require_approval_for"], list)


# --- Runs ---

def test_start_run_success():
    r = client.post("/runs", json={
        "workflow_name": "Research & Report",
        "goal": "Calculate 2 + 2 and summarize the result",
        "require_approval_for": [],
    })
    assert r.status_code == 200
    d = r.json()
    assert "run_id" in d
    assert d["workflow_name"] == "Research & Report"
    assert isinstance(d["run_id"], str) and d["run_id"]


def test_get_runs():
    r = client.get("/runs")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_run_not_found():
    r = client.get("/runs/nonexistent-run-id-xyz")
    assert r.status_code == 404


def test_run_history():
    r = client.get("/runs/history/all")
    assert r.status_code == 200
    d = r.json()
    assert "total" in d
    assert "items" in d


def test_cancel_nonexistent_run():
    r = client.delete("/runs/nonexistent-id-xyz")
    assert r.status_code == 404


def test_approve_step_nonexistent_run():
    r = client.post(
        "/runs/nonexistent/steps/nonexistent/approve",
        json={"approved": True},
    )
    assert r.status_code == 404


# --- Tool Execution Unit Tests ---

def test_tool_calculator():
    from agents.tools import execute_tool
    result = execute_tool("calculator", {"expression": "2 + 2 * 3"})
    assert "result" in result
    assert result["result"] == 8


def test_tool_calculator_invalid():
    from agents.tools import execute_tool
    result = execute_tool("calculator", {"expression": "import os"})
    assert "result" in result or "error" in result


def test_tool_web_search():
    from agents.tools import execute_tool
    result = execute_tool("web_search", {"query": "Python FastAPI", "max_results": 2})
    assert "results" in result
    assert len(result["results"]) == 2


def test_tool_summarize_bullet():
    from agents.tools import execute_tool
    result = execute_tool("summarize_text", {
        "text": "Machine learning is powerful. AI is transforming industries. Deep learning enables complex tasks.",
        "max_sentences": 2,
        "style": "bullet",
    })
    assert "summary" in result
    assert "•" in result["summary"]


def test_tool_extract_keywords():
    from agents.tools import execute_tool
    result = execute_tool("extract_keywords", {"text": "Python machine learning deep learning neural networks", "top_n": 5})
    assert "keywords" in result
    assert len(result["keywords"]) > 0


def test_tool_read_data():
    from agents.tools import execute_tool
    result = execute_tool("read_data", {"source": "sales_data", "format": "csv"})
    assert "row_count" in result
    assert result["format"] == "csv"


def test_tool_analyze_data():
    from agents.tools import execute_tool
    result = execute_tool("analyze_data", {"source": "metrics", "metrics": ["count", "mean", "max"]})
    assert "analysis" in result
    assert "count" in result["analysis"]


def test_tool_requires_approval():
    from agents.tools import tool_requires_approval
    assert tool_requires_approval("send_email") is True
    assert tool_requires_approval("write_file") is True
    assert tool_requires_approval("calculator") is False
    assert tool_requires_approval("web_search") is False
    assert tool_requires_approval("web_search", override_list=["web_search"]) is True


def test_unknown_tool():
    from agents.tools import execute_tool
    result = execute_tool("unknown_tool_xyz", {})
    assert "error" in result


# Cleanup
def teardown_module(module):
    engine.dispose()
    import gc; gc.collect()
    try:
        os.remove("test_agent_platform.db")
    except (FileNotFoundError, PermissionError):
        pass
