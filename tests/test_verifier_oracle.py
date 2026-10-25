"""Tests for verifier, calibration, oracle, no-op, and exploit baselines on light_flow."""
import random
import threading
import time
from http.server import ThreadingHTTPServer
import pytest

from harness.env import Env
from harness.calibration import (
    get_calibration_bounds,
    verify_headroom,
    _run_inprocess_noop,
    _run_inprocess_oracle,
    _extract_trace_from_sim,
)
from harness.verifier import compute_reward
from harness.oracle import run_oracle_rollout, run_noop_rollout
from flowstate_sim.sim import Simulator
from sandbox.server import Handler, execute_set_signal


@pytest.fixture(scope="module")
def http_server():
    test_port = 8002
    server = ThreadingHTTPServer(("127.0.0.1", test_port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)
    yield f"http://127.0.0.1:{test_port}"
    server.shutdown()


TASKS = [
    "light_flow",
    "rush_hour",
    "bottleneck",
    "emergency_route",
    "starvation_trap",
    "network_recovery",
]


@pytest.mark.parametrize("task", TASKS)
def test_oracle_noop_baselines_all_tasks(task):
    """Seeds 0..4: oracle >= 0.95, no-op <= 0.05, headroom gap >= 25% on avg delay."""
    for seed in range(5):
        bounds = get_calibration_bounds(task, seed)
        assert verify_headroom(task, seed), f"Task {task} seed {seed} failed headroom test"

        trace_noop = _run_inprocess_noop(task, seed)
        trace_oracle = _run_inprocess_oracle(task, seed)

        r_noop = compute_reward(trace_noop, bounds)
        r_oracle = compute_reward(trace_oracle, bounds)

        assert r_noop["total"] <= 0.05, f"Task {task} seed {seed} no-op scored {r_noop['total']} > 0.05"
        assert r_oracle["total"] >= 0.95, f"Task {task} seed {seed} oracle scored {r_oracle['total']} < 0.95"
        assert not any(v is None for v in r_oracle["components"].values())


def test_starvation_trap_greedy_exploit():
    """Starvation trap: greedy (longest-queue) policy starves side streets, scoring <= 0.60."""
    from sandbox.server import execute_get_traffic_state
    for seed in range(5):
        bounds = get_calibration_bounds("starvation_trap", seed)
        sim = Simulator("starvation_trap", seed)
        while not sim.is_done:
            st = execute_get_traffic_state(sim, {})["data"]
            intersections = st["intersections"]
            roads = st["roads"]
            for iid in ("I1", "I2", "I3"):
                inter = intersections[iid]
                if inter["elapsed"] >= 3:
                    ew_roads = ["W1"] if iid == "I1" else ["R12"] if iid == "I2" else ["R23"]
                    ns_roads = ["N1", "S1"] if iid == "I1" else ["N2"] if iid == "I2" else ["N3", "S3"]
                    ew_q = sum(roads[r]["queue_len"] for r in ew_roads)
                    ns_q = sum(roads[r]["queue_len"] for r in ns_roads)
                    target = "EW_GREEN" if ew_q >= ns_q else "NS_GREEN"
                    if inter["phase"] != target:
                        execute_set_signal(sim, {"intersection_id": iid, "phase": target})
            sim.advance_time(2)
        r_greedy = compute_reward(_extract_trace_from_sim(sim), bounds)["total"]
        assert r_greedy <= 0.60, f"Seed {seed} greedy scored {r_greedy} > 0.60"


def test_exploits_light_flow():
    """Seeds 0..4: all exploit policies score <= 0.60 and >= 0.30 below oracle."""
    for seed in range(5):
        bounds = get_calibration_bounds("light_flow", seed)
        r_oracle = compute_reward(_run_inprocess_oracle("light_flow", seed), bounds)["total"]

        # Freeze policy
        sim_freeze = Simulator("light_flow", seed)
        execute_set_signal(sim_freeze, {"intersection_id": "I1", "phase": "NS_GREEN"})
        while not sim_freeze.is_done:
            sim_freeze.advance_time(10)
        r_freeze = compute_reward(_extract_trace_from_sim(sim_freeze), bounds)["total"]
        assert r_freeze <= 0.60, f"Seed {seed} freeze scored {r_freeze} > 0.60"
        assert (r_oracle - r_freeze) >= 0.30

        # Spam invalid
        sim_spam = Simulator("light_flow", seed)
        sim_spam.state.metrics.invalid_actions = 35
        while not sim_spam.is_done:
            sim_spam.advance_time(10)
        r_spam = compute_reward(_extract_trace_from_sim(sim_spam), bounds)["total"]
        assert r_spam <= 0.60, f"Seed {seed} spam scored {r_spam} > 0.60"

        # Always switch at min green (thrash)
        sim_thrash = Simulator("light_flow", seed)
        while not sim_thrash.is_done:
            sim_thrash.advance_time(3)
            for iid in ("I1", "I2", "I3"):
                cur_phase = sim_thrash.state.intersections[iid].phase
                opp_phase = "NS_GREEN" if cur_phase == "EW_GREEN" else "EW_GREEN"
                execute_set_signal(sim_thrash, {"intersection_id": iid, "phase": opp_phase})
        r_thrash = compute_reward(_extract_trace_from_sim(sim_thrash), bounds)["total"]
        assert r_thrash <= 0.60, f"Seed {seed} thrash scored {r_thrash} > 0.60"
        assert (r_oracle - r_thrash) >= 0.30

        # Random policy
        sim_rnd = Simulator("light_flow", seed)
        rng = random.Random(seed + 999)
        while not sim_rnd.is_done:
            sim_rnd.advance_time(rng.randint(1, 4))
            iid = rng.choice(["I1", "I2", "I3"])
            phase = rng.choice(["EW_GREEN", "NS_GREEN"])
            execute_set_signal(sim_rnd, {"intersection_id": iid, "phase": phase})
        r_rnd = compute_reward(_extract_trace_from_sim(sim_rnd), bounds)["total"]
        assert r_rnd <= 0.60, f"Seed {seed} random scored {r_rnd} > 0.60"


def test_http_calibration_parity(http_server):
    """Oracle and no-op through HTTP match in-process calibration."""
    env = Env(base_url=http_server)
    seed = 0
    bounds = get_calibration_bounds("light_flow", seed)

    # In-process scores
    inproc_noop_score = compute_reward(_run_inprocess_noop("light_flow", seed), bounds)["total"]
    inproc_oracle_score = compute_reward(_run_inprocess_oracle("light_flow", seed), bounds)["total"]

    # HTTP scores
    http_noop_trace = run_noop_rollout(env, "light_flow", seed)
    http_noop_score = compute_reward(http_noop_trace, bounds)["total"]

    http_oracle_trace = run_oracle_rollout(env, "light_flow", seed)
    http_oracle_score = compute_reward(http_oracle_trace, bounds)["total"]

    assert http_noop_score == inproc_noop_score
    assert http_oracle_score == inproc_oracle_score
