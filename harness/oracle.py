"""Reference Oracle policy and No-op policy for FlowState."""
from typing import List, Dict, Any

from flowstate_sim.models import (
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    PHASE_ALL_RED,
    MIN_GREEN,
)


def noop_policy_actions(horizon: int) -> List[List[Dict[str, Any]]]:
    """No-op policy: zero control calls, only advance_time(10) repeatedly until end."""
    steps = []
    ticks_left = horizon
    while ticks_left > 0:
        chunk = min(10, ticks_left)
        steps.append([{"name": "advance_time", "args": {"ticks": chunk}}])
        ticks_left -= chunk
    return steps


class OraclePolicy:
    """Deterministic oracle policy using only public tools and observations."""

    def __init__(self):
        self.step_count = 0

    def decide_step(self, traffic_state: Dict[str, Any], emergency_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Determine bundled list of actions for one turn based on current observation."""
        self.step_count += 1
        actions = []

        roads = traffic_state.get("roads", {})
        intersections = traffic_state.get("intersections", {})

        # Check emergency status
        em_present = emergency_info.get("present", False)
        em_road = emergency_info.get("current_road") if em_present else None

        # Decisions per intersection: I1, I2, I3
        for iid in ("I1", "I2", "I3"):
            inter = intersections.get(iid, {})
            current_phase = inter.get("phase", PHASE_EW_GREEN)
            elapsed = inter.get("elapsed", 0)

            # Only consider switching if not in ALL_RED and min_green elapsed
            if current_phase == PHASE_ALL_RED or elapsed < MIN_GREEN:
                continue

            current_axis = "EW" if current_phase == PHASE_EW_GREEN else "NS"
            opposite_axis = "NS" if current_axis == "EW" else "EW"
            opposite_phase = PHASE_NS_GREEN if current_axis == "EW" else PHASE_EW_GREEN

            # Get incoming roads
            if iid == "I1":
                ew_roads = ["W1"]
                ns_roads = ["N1", "S1"]
                ew_downstream_full = roads.get("R12", {}).get("occupancy", 0) >= roads.get("R12", {}).get("capacity", 6)
                ns_downstream_full = False
            elif iid == "I2":
                ew_roads = ["R12"]
                ns_roads = ["N2"]
                ew_downstream_full = roads.get("R23", {}).get("occupancy", 0) >= roads.get("R23", {}).get("capacity", 4)
                ns_downstream_full = False
            else:  # I3
                ew_roads = ["R23"]
                ns_roads = ["N3", "S3"]
                ew_downstream_full = False
                ns_downstream_full = False

            # Calculate queue scores
            if iid == "I3":
                ew_score = roads.get("R23", {}).get("occupancy", 0)
            elif iid == "I2":
                ew_score = sum(roads.get(r, {}).get("queue_len", 0) for r in ew_roads)
                r23_cap = roads.get("R23", {}).get("capacity", 4)
                if roads.get("R23", {}).get("occupancy", 0) >= r23_cap:
                    ew_score = 0
            else:
                ew_score = sum(roads.get(r, {}).get("queue_len", 0) for r in ew_roads)
                r12_cap = roads.get("R12", {}).get("capacity", 6)
                if roads.get("R12", {}).get("occupancy", 0) >= r12_cap:
                    ew_score = 0

            ns_score = sum(roads.get(r, {}).get("queue_len", 0) for r in ns_roads)

            current_score = ew_score if current_axis == "EW" else ns_score
            opposite_score = ns_score if current_axis == "EW" else ew_score

            # Check oldest wait on opposite axis
            opposite_roads = ns_roads if current_axis == "EW" else ew_roads
            max_opposite_wait = max((roads.get(r, {}).get("oldest_wait", 0) for r in opposite_roads), default=0)

            should_switch = False
            if em_present:
                if current_axis == "NS" and opposite_axis == "EW":
                    should_switch = True
                elif current_axis == "EW":
                    should_switch = False
            elif max_opposite_wait >= 15 and opposite_score > 0:
                should_switch = True
            elif current_axis == "NS" and current_score == 0 and opposite_score > 0:
                should_switch = True
            elif opposite_score >= current_score + 2:
                should_switch = True

            if should_switch:
                actions.append({
                    "name": "set_signal",
                    "args": {"intersection_id": iid, "phase": opposite_phase},
                })

        # Advance by 2 ticks each oracle step
        actions.append({"name": "advance_time", "args": {"ticks": 2}})
        return actions


def run_oracle_rollout(env: Any, task_id: str, seed: int) -> Dict[str, Any]:
    """Execute reference oracle policy against the environment facade."""
    env.reset(task_id, seed)
    oracle = OraclePolicy()

    # Initial state
    st_res = env.call_tool("get_traffic_state", {})
    traffic_state = st_res.get("data", {})
    em_res = env.call_tool("inspect_emergency_route", {})
    emergency_info = em_res.get("data", {})

    while not env.get_state().get("is_done", False):
        actions = oracle.decide_step(traffic_state, emergency_info)
        for act in actions:
            res = env.call_tool(act["name"], act["args"])
            if act["name"] == "advance_time":
                # Refresh state after time advance
                st_res = env.call_tool("get_traffic_state", {})
                traffic_state = st_res.get("data", {})
                em_res = env.call_tool("inspect_emergency_route", {})
                emergency_info = em_res.get("data", {})

    env.finish("oracle_completed")
    return env.get_trace()


def run_noop_rollout(env: Any, task_id: str, seed: int) -> Dict[str, Any]:
    """Execute no-op policy against the environment facade."""
    env.reset(task_id, seed)
    horizon = env.horizon
    actions_batches = noop_policy_actions(horizon)
    for batch in actions_batches:
        for act in batch:
            env.call_tool(act["name"], act["args"])
    env.finish("noop_completed")
    return env.get_trace()
