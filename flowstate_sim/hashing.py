"""Deterministic state hashing for FlowState."""
import hashlib
import json
from typing import Dict, Any


def compute_canonical_state(state: Any, arrival_schedule: list) -> Dict[str, Any]:
    """Build canonical state dictionary with ints and strings only."""
    # Build deterministic representations of intersections
    intersections = {}
    for iid in sorted(state.intersections.keys()):
        inter = state.intersections[iid]
        intersections[iid] = {
            "duration": inter.duration,
            "elapsed": inter.elapsed,
            "id": inter.id,
            "phase": inter.phase,
            "remaining": inter.remaining,
            "target_phase": inter.target_phase,
        }

    # Build deterministic representations of road contents
    roads = {}
    for rid in sorted(state.roads.keys()):
        roads[rid] = {
            "backlog": list(state.road_backlog.get(rid, [])),
            "capacity": state.roads[rid].capacity,
            "on_road": list(state.road_on_road.get(rid, [])),
            "queued": list(state.road_queued.get(rid, [])),
        }

    # Build deterministic representations of vehicles
    vehicles = {}
    for vid in sorted(state.vehicles.keys()):
        veh = state.vehicles[vid]
        vehicles[vid] = {
            "completed_tick": veh.completed_tick,
            "consecutive_wait": veh.consecutive_wait,
            "id": veh.id,
            "is_emergency": veh.is_emergency,
            "last_served_tick": veh.last_served_tick,
            "route": list(veh.route),
            "route_idx": veh.route_idx,
            "spawn_tick": veh.spawn_tick,
            "status": veh.status,
            "travel_remaining": veh.travel_remaining,
            "wait_ticks": veh.wait_ticks,
        }

    canonical = {
        "arrival_schedule": arrival_schedule,
        "horizon": state.horizon,
        "intersections": intersections,
        "roads": roads,
        "tick": state.tick,
        "vehicles": vehicles,
    }
    return canonical


def compute_state_hash(state: Any, arrival_schedule: list) -> str:
    """Compute sha256 of canonical state and return full hex digest."""
    canonical = compute_canonical_state(state, arrival_schedule)
    dumped = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
