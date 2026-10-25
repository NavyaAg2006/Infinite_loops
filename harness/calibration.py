"""Calibration determining metric bounds from reference rollouts per seed."""
from typing import Dict, Tuple, Any

from flowstate_sim.sim import Simulator
from flowstate_sim.models import (
    STATUS_BACKLOG,
    STATUS_ON_ROAD,
    STATUS_QUEUED,
    STATUS_COMPLETED,
)
from .verifier import compute_trace_metrics
from .oracle import OraclePolicy, noop_policy_actions

# In-memory cache: (task_id, seed) -> bounds_dict
CALIBRATION_CACHE: Dict[Tuple[str, int], Dict[str, Tuple[float, float]]] = {}


def _extract_trace_from_sim(sim: Simulator) -> Dict[str, Any]:
    vehicles_summary = {}
    for vid, veh in sim.state.vehicles.items():
        vehicles_summary[vid] = {
            "id": veh.id,
            "is_emergency": veh.is_emergency,
            "spawn_tick": veh.spawn_tick,
            "status": veh.status,
            "wait_ticks": veh.wait_ticks,
            "consecutive_wait": veh.consecutive_wait,
            "completed_tick": veh.completed_tick,
        }

    return {
        "task_id": sim.task_id,
        "seed": sim.seed,
        "horizon": sim.horizon,
        "final_tick": sim.state.tick,
        "final_state_hash": sim.get_state_hash(),
        "metrics": sim.state.metrics.to_dict(),
        "vehicles": vehicles_summary,
        "alerts": [a.to_dict() for a in sim.state.alerts],
    }


def _run_inprocess_noop(task_id: str, seed: int) -> Dict[str, Any]:
    sim = Simulator(task_id, seed)
    batches = noop_policy_actions(sim.horizon)
    for batch in batches:
        for act in batch:
            sim.advance_time(act["args"]["ticks"])
    while not sim.is_done:
        sim.tick()
    return _extract_trace_from_sim(sim)


# ---------------------------------------------------------------------------
# Inline helpers replacing the removed `from sandbox.server import ...`.
# The harness container does not have sandbox/ on its Python path; these
# three functions replicate the same logic using direct Simulator access.
# ---------------------------------------------------------------------------

def _traffic_state(sim: Simulator) -> Dict[str, Any]:
    """Replicate execute_get_traffic_state without the sandbox HTTP layer."""
    roads_info = {}
    for rid, road in sorted(sim.state.roads.items()):
        if road.is_exit:
            continue
        q = sim.state.road_queued[rid]
        oldest_wait = max((sim.state.vehicles[vid].wait_ticks for vid in q), default=0)
        roads_info[rid] = {
            "queue_len": len(q),
            "oldest_wait": oldest_wait,
            "occupancy": sim._get_road_occupancy(rid),
            "capacity": road.capacity,
        }
    intersections_info = {}
    for iid, inter in sorted(sim.state.intersections.items()):
        intersections_info[iid] = {
            "phase": inter.phase,
            "ticks_remaining": inter.remaining,
            "elapsed": inter.elapsed,
        }
    return {"roads": roads_info, "intersections": intersections_info}


def _emergency_info(sim: Simulator) -> Dict[str, Any]:
    """Replicate execute_inspect_emergency_route without the sandbox HTTP layer."""
    for veh in sim.state.vehicles.values():
        if veh.is_emergency and veh.status != STATUS_COMPLETED:
            return {
                "present": True,
                "vehicle_id": veh.id,
                "current_road": veh.current_road_id,
                "status": veh.status,
                "route": veh.route,
                "route_idx": veh.route_idx,
                "wait_ticks": veh.wait_ticks,
            }
    return {"present": False}


def _do_set_signal(sim: Simulator, args: Dict[str, Any]) -> None:
    """Replicate execute_set_signal without the sandbox HTTP layer."""
    from flowstate_sim.signals import SignalManager
    iid = args.get("intersection_id")
    phase = args.get("phase")
    if iid and phase:
        inter = sim.state.intersections.get(iid)
        if inter:
            SignalManager.set_signal(inter, phase)


def _run_inprocess_oracle(task_id: str, seed: int) -> Dict[str, Any]:
    sim = Simulator(task_id, seed)
    oracle = OraclePolicy()

    while not sim.is_done:
        st_data = _traffic_state(sim)
        em_data = _emergency_info(sim)
        actions = oracle.decide_step(st_data, em_data)

        for act in actions:
            name = act["name"]
            args = act["args"]
            if name == "set_signal":
                _do_set_signal(sim, args)
            elif name == "advance_time":
                sim.advance_time(args["ticks"])

    while not sim.is_done:
        sim.tick()
    return _extract_trace_from_sim(sim)


def get_calibration_bounds(task_id: str, seed: int) -> Dict[str, Tuple[float, float]]:
    """Return calibrated (x_bad, x_good) bounds for the given task and seed."""
    key = (task_id, seed)
    if key in CALIBRATION_CACHE:
        return CALIBRATION_CACHE[key]

    trace_noop = _run_inprocess_noop(task_id, seed)
    trace_oracle = _run_inprocess_oracle(task_id, seed)

    m_bad = compute_trace_metrics(trace_noop)
    m_oracle = compute_trace_metrics(trace_oracle)

    bounds = {}
    # Lower is better: avg_delay, queue_area, p95_wait, emergency_travel_time
    for metric_name in ("avg_delay", "queue_area", "p95_wait", "emergency_travel_time"):
        x_bad = m_bad[metric_name]
        x_oracle = m_oracle[metric_name]
        # x_good = x_oracle + 0.10 * (x_bad - x_oracle) (slightly looser so oracle clips to 1.0)
        gap = max(0.0, x_bad - x_oracle)
        x_good = x_oracle + 0.10 * gap
        bounds[metric_name] = (x_bad, x_good)

    # Higher is better: completion_rate
    c_bad = m_bad["completion_rate"]
    c_oracle = m_oracle["completion_rate"]
    c_gap = max(0.0, c_oracle - c_bad)
    c_good = c_oracle - 0.10 * c_gap
    bounds["completion_rate"] = (c_bad, c_good)

    CALIBRATION_CACHE[key] = bounds
    return bounds


def verify_headroom(task_id: str, seed: int) -> bool:
    """Headroom test: (x_bad - x_oracle) >= 0.25 * x_bad on avg delay."""
    trace_noop = _run_inprocess_noop(task_id, seed)
    trace_oracle = _run_inprocess_oracle(task_id, seed)

    m_bad = compute_trace_metrics(trace_noop)
    m_oracle = compute_trace_metrics(trace_oracle)

    bad_delay = m_bad["avg_delay"]
    oracle_delay = m_oracle["avg_delay"]
    gap = bad_delay - oracle_delay
    return gap >= 0.25 * bad_delay
