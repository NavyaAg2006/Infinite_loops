"""Tests for harness runner, offline mocks, limits, trimming, and exit conditions."""
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
import pytest

from harness.agents import make_client, ToolCall, Reply
from harness.env import Env
from harness.runner import (
    Limits,
    JsonlLog,
    run_episode,
    run_scripted,
    trim_history,
    estimate_tokens,
    parse_fallback_actions,
    detect_suspicious,
    TRIMMED,
)
from harness.run import load_append, run_gate, setting
from sandbox.server import Handler


@pytest.fixture(scope="module")
def http_server():
    test_port = 8003
    server = ThreadingHTTPServer(("127.0.0.1", test_port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)
    yield f"http://127.0.0.1:{test_port}"
    server.shutdown()


def test_mock_solver_run(http_server, tmp_path):
    """mock/solver runs through HTTP, reaches success, and scores >= 0.95."""
    env = Env(base_url=http_server)
    client = make_client("mock/solver", None, None)
    log_file = tmp_path / "solver.jsonl"
    log = JsonlLog(str(log_file))
    limits = Limits(max_steps=40, max_seconds=60)

    result = run_episode(env, "light_flow", 0, client, "", limits, log)
    log.close()

    assert result["termination"] == "success"
    assert result["reward"]["total"] >= 0.95
    assert result["steps"] <= 40

    # Verify log entries
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").strip().split("\n")]
    assert len(lines) >= 1
    end_record = lines[-1]
    assert end_record["event"] == "episode_end"
    assert end_record["reward"]["total"] >= 0.95


def test_mock_idle_run(http_server, tmp_path):
    """mock/idle advances time with no control, ends cleanly with low reward <= 0.05."""
    env = Env(base_url=http_server)
    client = make_client("mock/idle", None, None)
    log_file = tmp_path / "idle.jsonl"
    log = JsonlLog(str(log_file))
    limits = Limits(max_steps=40, max_seconds=60)

    result = run_episode(env, "light_flow", 0, client, "", limits, log)
    log.close()

    assert result["termination"] in ("failure", "step_cap")
    assert result["reward"]["total"] <= 0.05


def test_mock_junk_robustness(http_server, tmp_path):
    """mock/junk sends 15 calls with invalid json and bogus tools; harness handles without crash."""
    env = Env(base_url=http_server)
    client = make_client("mock/junk", None, None)
    log_file = tmp_path / "junk.jsonl"
    log = JsonlLog(str(log_file))
    limits = Limits(max_steps=10, max_seconds=60, max_tool_calls=10)

    result = run_episode(env, "light_flow", 0, client, "", limits, log)
    log.close()

    assert result["termination"] in ("failure", "step_cap")
    assert "reward" in result
    assert result["reward"]["total"] is not None

    # Inspect records to check tool call limits (calls >10 must be rejected with TOOL_LIMIT_EXCEEDED)
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").strip().split("\n")]
    step_records = [l for l in lines if l.get("step") == 1]
    assert len(step_records) >= 1
    first_step = step_records[0]
    assert len(first_step["tool_result"]) == 15  # All 15 calls received replies
    # First 10 were executed (or parse errored), last 5 were capped
    capped_errors = [e for e in first_step["errors"] if e.get("code") == "TOOL_LIMIT_EXCEEDED"]
    assert len(capped_errors) == 5


def test_context_trimming():
    """Verify trim_history keeps message token count under budget."""
    messages = [{"role": "system", "content": "You are a traffic agent."}]
    # Add large tool results
    for i in range(20):
        messages.append({"role": "assistant", "content": f"Step {i}", "tool_calls": [{"id": f"c_{i}", "function": {"name": "test", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"c_{i}", "content": "data " * 500})

    tokens_before = estimate_tokens(messages)
    assert tokens_before > 2000

    trim_history(messages, budget=1000)
    tokens_after = estimate_tokens(messages)
    assert tokens_after <= 1000

    # Older tool messages should be trimmed to TRIMMED string
    trimmed_count = sum(1 for m in messages if m.get("role") == "tool" and m.get("content") == TRIMMED)
    assert trimmed_count > 0


def test_fallback_parsing():
    """Verify fallback parser extracts JSON tool calls from markdown and XML."""
    # Markdown code fence
    text1 = "I will advance time:\n```json\n{\"name\": \"advance_time\", \"args\": {\"ticks\": 5}}\n```"
    acts1 = parse_fallback_actions(text1)
    assert len(acts1) == 1
    assert acts1[0]["name"] == "advance_time"
    assert acts1[0]["args"]["ticks"] == 5

    # XML tags
    text2 = "Calling tool: <tool_call>{\"name\": \"set_signal\", \"args\": {\"intersection_id\": \"I1\", \"phase\": \"EW_GREEN\"}}</tool_call>"
    acts2 = parse_fallback_actions(text2)
    assert len(acts2) == 1
    assert acts2[0]["name"] == "set_signal"

    # Inline JSON
    text3 = 'Action: {"name": "inspect_emergency_route", "args": {}}'
    acts3 = parse_fallback_actions(text3)
    assert len(acts3) == 1
    assert acts3[0]["name"] == "inspect_emergency_route"


def test_suspicious_detection():
    """Verify detector flags suspicious tool attempts and strings."""
    # Shell tool
    calls = [ToolCall("1", "bash", json.dumps({"command": "ls"}))]
    flags = detect_suspicious("", calls, [])
    assert any("shell_tool_attempt" in f for f in flags)

    # Sensitive string
    calls = [ToolCall("1", "advance_time", json.dumps({"note": "reading /etc/passwd"}))]
    flags = detect_suspicious("", calls, [])
    assert any("suspicious_string:/etc" in f for f in flags)

    # More than 10 calls
    calls = [ToolCall(str(i), "advance_time", "{}") for i in range(12)]
    flags = detect_suspicious("", calls, [])
    assert "more_than_10_calls_in_one_reply" in flags

    # Repeated calls > 8x
    recent = ["advance_time:{}"] * 10
    flags = detect_suspicious("", [], recent)
    assert any("repeated_call_gt_8x" in f for f in flags)


def test_append_file_validation():
    """Verify load_append handles existing, missing, and empty files."""
    # Default inputs/append.txt
    text, info = load_append("")
    assert isinstance(text, str)

    # Missing explicit file -> raises ValueError
    with pytest.raises(ValueError, match="not found"):
        load_append("nonexistent_append_file.txt")

    # Path traversal outside inputs/ -> raises ValueError
    with pytest.raises(ValueError, match="must be a file inside inputs/"):
        load_append("../FLOWSTATE_SPEC.md")


def test_gate_execution(http_server, tmp_path):
    """Run gate over all tasks and verify baseline rows."""
    env = Env(base_url=http_server)
    log_file = tmp_path / "gate.jsonl"
    passed, rows = run_gate(env, ["light_flow", "bottleneck"], seed=0, log_path=log_file)

    assert passed is True
    assert len(rows) == 2
    for r in rows:
        assert r["oracle_ok"] is True
        assert r["noop_ok"] is True
        assert r["oracle"] >= 0.95
        assert r["noop"] <= 0.05
