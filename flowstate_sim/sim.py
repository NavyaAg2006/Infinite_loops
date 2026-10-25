"""Pure-Python discrete-event traffic simulator for FlowState."""
import json
from typing import Dict, Any, List, Optional, Tuple
from .models import (
    Vehicle,
    Road,
    Intersection,
    Alert,
    Metrics,
    SimulationState,
    STATUS_BACKLOG,
    STATUS_ON_ROAD,
    STATUS_QUEUED,
    STATUS_COMPLETED,
    PHASE_ALL_RED,
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
)
from .graph import build_network, Network, SERVICE_ORDER
from .signals import SignalManager
from .scenarios import get_scenario
from .hashing import compute_state_hash


class Simulator:
    """Discrete-event traffic simulator executing fixed 7-step tick order."""

    def __init__(self, task_id: str, seed: int):
        self.task_id = task_id
        self.seed = seed
        self.scenario = get_scenario(task_id, seed)
        self.horizon = self.scenario["horizon"]
        self.arrival_schedule = self.scenario["arrivals"]
        self.incident = self.scenario.get("incident")
        self.network = build_network(bottleneck_cap=self.scenario.get("bottleneck_cap", 4))

        self.state = SimulationState(
            tick=0,
            horizon=self.horizon,
            intersections=self.network.intersections,
            roads=self.network.roads,
            vehicles={},
            road_queued={rid: [] for rid in self.network.roads},
            road_on_road={rid: [] for rid in self.network.roads},
            road_backlog={rid: [] for rid in self.network.roads},
            alerts=[],
            metrics=Metrics(),
            gridlock_tracker={rid: 0 for rid in self.network.roads},
        )
        self._emergency_spawned = False
        self._emergency_id = None
        for arr in self.arrival_schedule:
            if arr.get("is_emergency"):
                self._emergency_id = arr["id"]

    @property
    def is_done(self) -> bool:
        return self.state.tick >= self.horizon

    def get_state_hash(self) -> str:
        return compute_state_hash(self.state, self.arrival_schedule)

    def _get_road_occupancy(self, road_id: str) -> int:
        """Counts vehicles on the road + queued at stop line."""
        return len(self.state.road_on_road[road_id]) + len(self.state.road_queued[road_id])

    def _drain_backlog_and_spawn(self) -> bool:
        """Step 1: Drain backlog (FIFO) as space frees, then spawn scheduled arrivals.
        
        Returns True if emergency vehicle spawned onto the network this tick.
        """
        emergency_just_entered = False

        # Drain existing backlog FIFO per road
        for road_id, road in self.state.roads.items():
            if road.is_exit:
                continue
            while len(self.state.road_backlog[road_id]) > 0:
                if self._get_road_occupancy(road_id) < road.capacity:
                    vid = self.state.road_backlog[road_id].pop(0)
                    veh = self.state.vehicles[vid]
                    veh.status = STATUS_ON_ROAD
                    veh.travel_remaining = road.travel_ticks
                    self.state.road_on_road[road_id].append(vid)
                else:
                    break

        # Spawn scheduled arrivals for this tick
        for arr in self.arrival_schedule:
            if arr["tick"] == self.state.tick:
                vid = arr["id"]
                route = list(arr["route"])
                is_emergency = arr.get("is_emergency", False)
                entry_road_id = route[0]
                entry_road = self.state.roads[entry_road_id]

                veh = Vehicle(
                    id=vid,
                    route=route,
                    route_idx=0,
                    is_emergency=is_emergency,
                    spawn_tick=self.state.tick,
                    status=STATUS_BACKLOG,
                    travel_remaining=0,
                    wait_ticks=0,
                    consecutive_wait=0,
                )
                self.state.vehicles[vid] = veh

                # Check entry road capacity
                if self._get_road_occupancy(entry_road_id) < entry_road.capacity:
                    veh.status = STATUS_ON_ROAD
                    veh.travel_remaining = entry_road.travel_ticks
                    self.state.road_on_road[entry_road_id].append(vid)
                else:
                    veh.status = STATUS_BACKLOG
                    self.state.road_backlog[entry_road_id].append(vid)

                if is_emergency:
                    self._emergency_spawned = True
                    emergency_just_entered = True
                    self.state.alerts.append(
                        Alert(
                            tick=self.state.tick,
                            type="EMERGENCY_ENTERED",
                            message=f"Emergency vehicle {vid} entered on {entry_road_id}",
                        )
                    )

        return emergency_just_entered

    def _advance_on_road(self) -> None:
        """Step 2: Advance on-road vehicles (remaining - 1); at 0 join queue (emergency at front) or complete."""
        for road_id, road in self.state.roads.items():
            remaining_on_road = []
            for vid in self.state.road_on_road[road_id]:
                veh = self.state.vehicles[vid]
                veh.travel_remaining -= 1
                if veh.travel_remaining <= 0:
                    if road.is_exit:
                        veh.status = STATUS_COMPLETED
                        veh.completed_tick = self.state.tick
                    else:
                        veh.status = STATUS_QUEUED
                        if veh.is_emergency:
                            self.state.road_queued[road_id].insert(0, vid)
                        else:
                            self.state.road_queued[road_id].append(vid)
                else:
                    remaining_on_road.append(vid)
            self.state.road_on_road[road_id] = remaining_on_road

    def _serve_intersections(self) -> None:
        """Step 3: Serve intersections in order I3, I2, I1."""
        for iid in SERVICE_ORDER:
            intersection = self.state.intersections[iid]
            if intersection.phase == PHASE_ALL_RED:
                continue

            active_axis = "EW" if intersection.phase == PHASE_EW_GREEN else "NS"
            incoming_roads = self.network.get_incoming_roads(iid, active_axis)

            for road_id in incoming_roads:
                released_count = 0
                while released_count < 2 and len(self.state.road_queued[road_id]) > 0:
                    vid = self.state.road_queued[road_id][0]
                    veh = self.state.vehicles[vid]

                    # Ensure vehicle served at most once per tick
                    if veh.last_served_tick == self.state.tick:
                        break

                    next_road_id = veh.next_road_id
                    if next_road_id is None:
                        # Should not happen on internal roads, but handle cleanly
                        self.state.road_queued[road_id].pop(0)
                        veh.status = STATUS_COMPLETED
                        veh.completed_tick = self.state.tick
                        released_count += 1
                        continue

                    next_road = self.state.roads[next_road_id]
                    # Capacity check on next road
                    if next_road.is_exit or self._get_road_occupancy(next_road_id) < next_road.capacity:
                        # Release vehicle
                        self.state.road_queued[road_id].pop(0)
                        veh.route_idx += 1
                        veh.status = STATUS_ON_ROAD
                        veh.travel_remaining = next_road.travel_ticks
                        veh.last_served_tick = self.state.tick
                        veh.consecutive_wait = 0
                        self.state.road_on_road[next_road_id].append(vid)
                        released_count += 1
                    else:
                        # Downstream road full, cannot release this vehicle
                        break

    def _update_waits(self) -> None:
        """Step 4: Wait counters +1 for queued and backlog; check starvation."""
        for vid, veh in self.state.vehicles.items():
            if veh.status in (STATUS_QUEUED, STATUS_BACKLOG):
                veh.wait_ticks += 1
                veh.consecutive_wait += 1
                if veh.consecutive_wait == 30:
                    self.state.metrics.starvation_events += 1
                    self.state.metrics.critical_events += 1
                    self.state.alerts.append(
                        Alert(
                            tick=self.state.tick,
                            type="STARVATION",
                            message=f"Vehicle {vid} has waited 30 consecutive ticks on road {veh.current_road_id}",
                        )
                    )
            else:
                veh.consecutive_wait = 0

    def _record_metrics_and_events(self) -> None:
        """Step 6: Record queue area, incidents, and check gridlock."""
        # Queue area = sum of queues over non-exit roads
        current_queue = sum(
            len(self.state.road_queued[rid])
            for rid, road in self.state.roads.items()
            if not road.is_exit
        )
        self.state.metrics.queue_area += current_queue

        # Incident handling (e.g. network_recovery)
        if self.incident:
            road_id = self.incident["road"]
            start_tick = self.incident["start_tick"]
            end_tick = self.incident["end_tick"]
            reduced_cap = self.incident["reduced_capacity"]
            road = self.state.roads[road_id]

            if self.state.tick == start_tick:
                road.capacity = reduced_cap
                self.state.alerts.append(
                    Alert(
                        tick=self.state.tick,
                        type="INCIDENT_START",
                        message=f"Incident on {road_id}: capacity reduced to {reduced_cap}",
                    )
                )
            elif self.state.tick == end_tick:
                road.capacity = road.base_capacity
                self.state.alerts.append(
                    Alert(
                        tick=self.state.tick,
                        type="INCIDENT_END",
                        message=f"Incident cleared on {road_id}: capacity restored to {road.base_capacity}",
                    )
                )

        # Gridlock check: road full with non-empty upstream queue >= 5 consecutive ticks
        for rid in ("R12", "R23"):
            road = self.state.roads[rid]
            is_full = self._get_road_occupancy(rid) >= road.capacity
            # Upstream roads that route into rid
            upstream_has_queue = False
            if rid == "R12":
                upstream_has_queue = any(
                    any(self.state.vehicles[v].next_road_id == "R12" for v in self.state.road_queued[u])
                    for u in ["W1", "N1"]
                )
            elif rid == "R23":
                upstream_has_queue = any(
                    self.state.vehicles[v].next_road_id == "R23" for v in self.state.road_queued["R12"]
                )

            if is_full and upstream_has_queue:
                self.state.gridlock_tracker[rid] += 1
                if self.state.gridlock_tracker[rid] == 5:
                    self.state.metrics.gridlock_events += 1
                    self.state.metrics.critical_events += 1
                    self.state.alerts.append(
                        Alert(
                            tick=self.state.tick,
                            type="GRIDLOCK",
                            message=f"Road {rid} has been full with upstream queue for 5 consecutive ticks",
                        )
                    )
            else:
                self.state.gridlock_tracker[rid] = 0

    def tick(self) -> bool:
        """Run a single tick in the exact 7-step order.
        
        Returns True if emergency vehicle entered network on this tick.
        """
        if self.is_done:
            return False

        # 1. Spawn scheduled arrivals onto entry roads (backlog drains first)
        emergency_entered = self._drain_backlog_and_spawn()

        # 2. Advance on-road vehicles
        self._advance_on_road()

        # 3. Serve intersections in order I3, I2, I1
        self._serve_intersections()

        # 4. Wait counters +1
        self._update_waits()

        # 5. Signals advance
        SignalManager.advance_signals(self.state.intersections)

        # 6. Record metrics and events
        self._record_metrics_and_events()

        # 7. tick += 1
        self.state.tick += 1

        return emergency_entered

    def advance_time(self, ticks: int) -> Dict[str, Any]:
        """Advance time by up to `ticks` steps [1..10], stopping early if emergency enters or horizon reached."""
        if not isinstance(ticks, int) or ticks < 1 or ticks > 10:
            raise ValueError(f"ticks must be an integer between 1 and 10, got {ticks}")

        actual_ticks = 0
        interrupted = None

        for _ in range(ticks):
            if self.is_done:
                break
            emergency_entered = self.tick()
            actual_ticks += 1
            if emergency_entered:
                interrupted = "emergency_entered"
                break

        completed_count = sum(1 for v in self.state.vehicles.values() if v.status == STATUS_COMPLETED)
        queues_per_intersection = {
            iid: sum(
                len(self.state.road_queued[r])
                for r in (self.network.get_incoming_roads(iid, "EW") + self.network.get_incoming_roads(iid, "NS"))
            )
            for iid in self.network.intersections
        }

        alerts_summary = [a.to_dict() for a in self.state.alerts[-5:]] if self.state.alerts else []

        result = {
            "ticks_advanced": actual_ticks,
            "tick": self.state.tick,
            "remaining": max(0, self.horizon - self.state.tick),
            "completed_count": completed_count,
            "queue_totals": queues_per_intersection,
            "alerts": alerts_summary,
        }
        if interrupted:
            result["interrupted"] = interrupted
        return result

    def get_traffic_state(self) -> Dict[str, Any]:
        """Return the complete traffic state snapshot."""
        roads_info = {}
        for rid, road in sorted(self.state.roads.items()):
            if road.is_exit:
                continue
            q = self.state.road_queued[rid]
            oldest_wait = max((self.state.vehicles[vid].wait_ticks for vid in q), default=0)
            roads_info[rid] = {
                "queue_len": len(q),
                "oldest_wait": oldest_wait,
                "occupancy": self._get_road_occupancy(rid),
                "capacity": road.capacity,
            }

        intersections_info = {}
        for iid, inter in sorted(self.state.intersections.items()):
            intersections_info[iid] = {
                "phase": inter.phase,
                "ticks_remaining": inter.remaining,
                "elapsed": inter.elapsed,
            }

        total_queued = sum(len(self.state.road_queued[r]) for r in self.state.roads if not self.state.roads[r].is_exit)
        total_backlog = sum(len(self.state.road_backlog[r]) for r in self.state.roads if not self.state.roads[r].is_exit)
        completed = sum(1 for v in self.state.vehicles.values() if v.status == STATUS_COMPLETED)

        em_info = {"present": False}
        for veh in self.state.vehicles.values():
            if veh.is_emergency and veh.status != STATUS_COMPLETED:
                em_info = {
                    "present": True,
                    "vehicle_id": veh.id,
                    "current_road": veh.current_road_id,
                    "status": veh.status,
                    "route": veh.route,
                    "route_idx": veh.route_idx,
                    "wait_ticks": veh.wait_ticks,
                }
                break

        return {
            "tick": self.state.tick,
            "horizon": self.horizon,
            "remaining_ticks": max(0, self.horizon - self.state.tick),
            "intersections": intersections_info,
            "roads": roads_info,
            "emergency": em_info,
            "totals": {
                "completed": completed,
                "total_queued": total_queued,
                "total_backlog": total_backlog,
            },
            "alerts": [a.to_dict() for a in self.state.alerts[-3:]] if self.state.alerts else [],
        }

    def format_traffic_state_prompt(self) -> str:
        """Format the complete traffic state snapshot into an LLM prompt string."""
        return format_traffic_state_dict(self.get_traffic_state())


def format_traffic_state_dict(data: Dict[str, Any]) -> str:
    """Format a traffic state dictionary into a clean prompt string."""
    tick = data.get("tick", 0)
    horizon = data.get("horizon", 60)
    rem = data.get("remaining_ticks", 0)

    intersections = data.get("intersections", {})
    inter_parts = []
    switchable = []
    locked = []
    for iid, inter in sorted(intersections.items()):
        phase = inter.get("phase")
        elapsed = inter.get("elapsed", 0)
        rem_ph = inter.get("ticks_remaining", 0)
        inter_parts.append(f"{iid}={phase} (elapsed:{elapsed}, rem:{rem_ph})")
        if elapsed >= 3:
            switchable.append(iid)
        else:
            locked.append(f"{iid} (elapsed={elapsed}<3)")

    inter_summary = ", ".join(inter_parts)
    switch_summary = f"SWITCHABLE (elapsed>=3): {', '.join(switchable) if switchable else 'None'} | LOCKED (DO NOT SWITCH, elapsed<3): {', '.join(locked) if locked else 'None'}"

    roads = data.get("roads", {})
    cross_streets = ["N1", "S1", "N2", "S2", "N3", "S3"]
    q_parts = []
    for cs in cross_streets:
        if cs in roads:
            q = roads[cs].get("queue_len", 0)
            w = roads[cs].get("oldest_wait", 0)
            if q > 0 or w > 0:
                q_parts.append(f"{cs}: q={q}, max_wait={w}")
    q_summary = ", ".join(q_parts) if q_parts else "All cross streets clear (0 queues)"

    r23 = roads.get("R23", {})
    r23_occ = f"R23 bottleneck occ={r23.get('occupancy', 0)}/{r23.get('capacity', 4)}"

    em = data.get("emergency", {})
    em_summary = (
        f"AMBULANCE ALERT: Vehicle {em.get('vehicle_id')} on {em.get('current_road')}, wait={em.get('wait_ticks')}!"
        if em.get("present")
        else "None"
    )

    flush_notice = (
        f"- FLUSH NOTICE: Only {rem} ticks remain! Set all switchable intersections to 'EW_GREEN' and advance_time(ticks=3) to flush all in-flight vehicles to exit XE3."
        if rem <= 15
        else "- NORMAL CONTROL: Balance corridor throughput, cross-street starvation, and bottleneck gating."
    )

    summary_lines = [
        f"CURRENT TRAFFIC STATE (Tick {tick}/{horizon}, Remaining: {rem} ticks):",
        f"- Active Signal Phases: {inter_summary}",
        f"- Signal Switchability: {switch_summary}",
        f"- Cross-Street Demand: {q_summary}",
        f"- Bottleneck: {r23_occ}",
        f"- Emergency: {em_summary}",
        f"{flush_notice}",
        "- ACTION REQUIREMENT: Every response MUST include advance_time(ticks=3) to advance the clock.",
        "Full State Snapshot JSON:",
        json.dumps(data),
    ]
    return "\n".join(summary_lines)

