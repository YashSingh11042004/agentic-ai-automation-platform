import sys
import os

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert "features" in d


def test_list_tools():
    r = client.get("/tools")
    assert r.status_code == 200
    tools = r.json()
    assert isinstance(tools, list)
    assert len(tools) > 0
    names = [t["name"] for t in tools]
    assert "web_search" in names
    assert "calculator" in names
    assert "send_email" in names


def test_start_run_missing_goal():
    r = client.post("/runs", json={"workflow_name": "Test", "goal": ""})
    # Empty goal should still create a run (validation at agent level)
    assert r.status_code in (200, 422)


def test_start_run_success():
    r = client.post("/runs", json={"workflow_name": "Test Run", "goal": "Calculate 2+2"})
    assert r.status_code == 200
    d = r.json()
    assert "run_id" in d
    assert d["workflow_name"] == "Test Run"
    return d["run_id"]


def test_get_runs():
    r = client.get("/runs")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_run_not_found():
    r = client.get("/runs/nonexistent-id-12345")
    assert r.status_code == 404


def test_tools_have_required_fields():
    r = client.get("/tools")
    tools = r.json()
    for tool in tools:
        assert "name" in tool
        assert "description" in tool
        assert "requires_approval" in tool
