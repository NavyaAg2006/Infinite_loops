"""Verifier computing deterministic reward from simulator trace."""
import math
from typing import Dict, Any, Tuple

PASS_SCORE = 0.95


def compute_trace_metrics(trace: Dict[str, Any]) -> Dict[str, float]:
    """Compute raw performance metrics from an execution trace."""
    horizon = trace["horizon"]
    final_tick = trace.get("final_tick", horizon)
    vehicles = trace.get("vehicles", {})
    metrics = trace.get("metrics", {})

    total_vehicles = len(vehicles)
    delays = []
    completed_count = 0
    emergency_travel_time = 0.0
    has_emergency = False
    emergency_arrived = False

    for vid, veh in vehicles.items():
        is_em = veh.get("is_emergency", False)
        status = veh.get("status")
        wait = veh.get("wait_ticks", 0)
        spawn_tick = veh.get("spawn_tick", 0)
        completed_tick = veh.get("completed_tick")

        if is_em:
            has_emergency = True
            if status == "completed" and completed_tick is not None:
                emergency_arrived = True
                emergency_travel_time = float(completed_tick - spawn_tick)
            else:
                emergency_arrived = False
                # Non-arrival penalty = (horizon - spawn_tick) + 20
                emergency_travel_time = float((horizon - spawn_tick) + 20)

        if status == "completed":
            completed_count += 1
            delays.append(float(wait))
        else:
            # Unfinished vehicles accrued wait + remaining horizon penalty
            unfinished_wait = wait + max(0, horizon - final_tick)
            delays.append(float(unfinished_wait))

    if not delays:
        avg_delay = 0.0
        p95_wait = 0.0
    else:
        avg_delay = sum(delays) / len(delays)
        sorted_delays = sorted(delays)
        # 95th percentile
        idx = min(len(sorted_delays) - 1, int(math.ceil(0.95 * len(sorted_delays))) - 1)
        p95_wait = sorted_delays[max(0, idx)]

    completion_rate = (completed_count / total_vehicles) if total_vehicles > 0 else 1.0
    queue_area = float(metrics.get("queue_area", 0))
    critical_events = int(metrics.get("critical_events", 0))
    invalid_actions = int(metrics.get("invalid_actions", 0))

    return {
        "avg_delay": avg_delay,
        "queue_area": queue_area,
        "completion_rate": completion_rate,
        "p95_wait": p95_wait,
        "has_emergency": has_emergency,
        "emergency_travel_time": emergency_travel_time,
        "emergency_arrived": emergency_arrived,
        "critical_events": critical_events,
        "invalid_actions": invalid_actions,
    }


def compute_reward(trace: Dict[str, Any], bounds: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
    """Calculate normalized reward according to §2.8 formulas."""
    raw = compute_trace_metrics(trace)

    def norm_lower(key: str) -> float:
        x = raw[key]
        x_bad, x_good = bounds[key]
        if abs(x_bad - x_good) <= 1e-6:
            return 0.0
        return max(0.0, min(1.0, (x_bad - x) / (x_bad - x_good)))

    def norm_higher(key: str) -> float:
        x = raw[key]
        x_bad, x_good = bounds[key]
        if abs(x_good - x_bad) <= 1e-6:
            return 0.0
        return max(0.0, min(1.0, (x - x_bad) / (x_good - x_bad)))

    p_delay = norm_lower("avg_delay")
    p_queue = norm_lower("queue_area")
    p_comp = norm_higher("completion_rate")
    p_fair = norm_lower("p95_wait")

    components = {
        "delay": round(p_delay, 4),
        "queue": round(p_queue, 4),
        "completion": round(p_comp, 4),
        "fairness": round(p_fair, 4),
    }

    has_em = raw["has_emergency"]
    if not has_em:
        # Weights: D .35, Q .20, C .25, F .20
        base = 0.35 * p_delay + 0.20 * p_queue + 0.25 * p_comp + 0.20 * p_fair
    else:
        p_em = norm_lower("emergency_travel_time")
        components["emergency"] = round(p_em, 4)
        # Weights: D .25, Q .15, C .15, F .15, E .30
        base = 0.25 * p_delay + 0.15 * p_queue + 0.15 * p_comp + 0.15 * p_fair + 0.30 * p_em

    safety_mult = max(0.5, 1.0 - min(0.5, 0.05 * raw["critical_events"]))
    valid_mult = max(0.7, 1.0 - min(0.3, 0.02 * raw["invalid_actions"]))

    total = base * safety_mult * valid_mult

    # Emergency task and emergency not arrived by horizon -> R = min(R, 0.35)
    if has_em and not raw["emergency_arrived"]:
        total = min(total, 0.35)

    total = max(0.0, min(1.0, round(total, 4)))

    return {
        "total": total,
        "base": round(base, 4),
        "safety_mult": round(safety_mult, 4),
        "valid_mult": round(valid_mult, 4),
        "components": components,
        "raw_metrics": {
            "avg_delay": round(raw["avg_delay"], 2),
            "queue_area": round(raw["queue_area"], 1),
            "completion_rate": round(raw["completion_rate"], 3),
            "p95_wait": round(raw["p95_wait"], 1),
            "critical_events": raw["critical_events"],
            "invalid_actions": raw["invalid_actions"],
        },
    }
