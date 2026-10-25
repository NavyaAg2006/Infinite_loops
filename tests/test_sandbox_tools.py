"""Tests for sandbox HTTP server, tools, fuzzing, and isolation."""
import random
import string
import threading
import time
from http.server import ThreadingHTTPServer
import pytest

from sandbox.server import Handler, PORT
from harness.env import Env
from flowstate_sim.sim import Simulator


@pytest.fixture(scope="module")
def http_server():
    """Start local sandbox HTTP server in a daemon thread on port 8001."""
    test_port = 8001
    server = ThreadingHTTPServer(("127.0.0.1", test_port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)
    yield f"http://127.0.0.1:{test_port}"
    server.shutdown()


def test_isolation_build_context():
    """Sandbox build context must not copy verifier, oracle, calibration, or tasks."""
    with open("Dockerfile.sandbox", "r", encoding="utf-8") as f:
        content = f.read()
    assert "COPY harness" not in content
    assert "verifier" not in content
    assert "oracle" not in content
    assert "calibration" not in content
    assert "tasks" not in content
    assert "COPY sandbox" in content
    assert "COPY flowstate_sim" in content


def test_http_scripted_episode(http_server):
    """Scripted client drives a full episode over HTTP."""
    env = Env(base_url=http_server)
    reset_data = env.reset("light_flow", 0)
    assert reset_data["ok"]
    initial_hash = env.current_state_hash
    assert initial_hash is not None

    # Step 1: get traffic state
    res = env.call_tool("get_traffic_state", {})
    assert res["ok"]
    assert "roads" in res["data"]
    assert "intersections" in res["data"]
    assert "totals" in res["data"]

    # Step 2: inspect intersection
    res = env.call_tool("inspect_intersection", {"intersection_id": "I1"})
    assert res["ok"]
    assert res["data"]["intersection_id"] == "I1"
    assert "incoming_roads" in res["data"]

    # Step 3: inspect emergency route (initially none in light_flow)
    res = env.call_tool("inspect_emergency_route", {})
    assert res["ok"]
    assert not res["data"]["present"]

    # Step 4: advance time
    res = env.call_tool("advance_time", {"ticks": 5})
    assert res["ok"]
    assert res["data"]["ticks_advanced"] == 5
    assert env.current_state_hash != initial_hash

    # Step 5: set green duration
    res = env.call_tool("set_green_duration", {"intersection_id": "I2", "ticks": 10})
    assert res["ok"]
    assert res["data"]["duration"] == 10

    # Settle to finish
    finish_res = env.finish("test_settle")
    assert finish_res["ok"]

    # Post-finish tool call must be rejected with EPISODE_OVER
    post_res = env.call_tool("get_traffic_state", {})
    assert not post_res["ok"]
    assert post_res["error"]["code"] == "EPISODE_OVER"

    # Verify trace retrieval with secret token
    trace = env.get_trace()
    assert trace["task_id"] == "light_flow"
    assert trace["seed"] == 0
    assert trace["final_tick"] == 60
    assert "metrics" in trace
    assert "vehicles" in trace


def test_trace_token_security(http_server):
    """Unauthorized /trace requests must be rejected with 403."""
    env = Env(base_url=http_server)
    env.reset("light_flow", 1)

    import requests

    # Without token
    r1 = requests.post(f"{http_server}/trace", json={})
    assert r1.status_code == 403

    # With bad token
    r2 = requests.post(f"{http_server}/trace", json={"trace_token": "wrong_secret"})
    assert r2.status_code == 403

    # With correct token
    r3 = requests.post(f"{http_server}/trace", json={"trace_token": env.trace_token})
    assert r3.status_code == 200
    assert r3.json()["ok"]


def test_fuzz_tools(http_server):
    """Fuzz >= 500 random junk calls: no exception, state hash and tick unchanged."""
    env = Env(base_url=http_server)
    env.reset("light_flow", 2)
    saved_hash = env.current_state_hash
    initial_tick = env.get_state()["tick"]

    random_types = [
        None,
        "",
        "junk_string",
        -999999,
        999999,
        3.14159,
        True,
        False,
        [],
        [1, 2, "a"],
        {"nested": "junk"},
    ]

    rng = random.Random(1337)
    junk_tool_names = [
        "bash",
        "sh",
        "exec",
        "eval",
        "read_file",
        "write_file",
        "open",
        "../etc/passwd",
        "",
        "unknown_func",
        "advance_time_bad",
    ]

    for _ in range(500):
        # 50% random tool name, 50% valid tool name with completely invalid args
        if rng.random() < 0.5:
            tool_name = rng.choice(junk_tool_names)
            args = {"random_arg": rng.choice(random_types)}
        else:
            tool_name = rng.choice([
                "get_traffic_state",
                "inspect_intersection",
                "set_signal",
                "set_green_duration",
                "inspect_emergency_route",
                "advance_time",
            ])
            # Corrupted arguments
            variant = rng.randint(0, 4)
            if variant == 0:
                args = "not_a_dict"
            elif variant == 1:
                args = {"extra_bogus_key": 123}
            elif variant == 2:
                args = {"intersection_id": rng.choice(random_types), "ticks": rng.choice(random_types)}
            elif variant == 3:
                args = {"ticks": rng.choice([-100, 0, 11, 999, "five", None])}
            else:
                args = {"intersection_id": "I99", "phase": "PURPLE_GREEN"}

        res = env.call_tool(tool_name, args)
        assert isinstance(res, dict)
        # All invalid calls must report ok == False and structured error
        if not res.get("ok"):
            assert "error" in res
            assert "code" in res["error"]
            assert "message" in res["error"]

    # Verify state hash and tick remain completely unchanged after 500 junk calls
    st = env.get_state()
    assert st["tick"] == initial_tick
    assert st["state_hash"] == saved_hash
