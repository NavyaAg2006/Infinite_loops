"""Data models for FlowState simulation."""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

STATUS_BACKLOG = "backlog"
STATUS_ON_ROAD = "on_road"
STATUS_QUEUED = "queued"
STATUS_COMPLETED = "completed"

VALID_STATUSES = {STATUS_BACKLOG, STATUS_ON_ROAD, STATUS_QUEUED, STATUS_COMPLETED}

PHASE_NS_GREEN = "NS_GREEN"
PHASE_EW_GREEN = "EW_GREEN"
PHASE_ALL_RED = "ALL_RED"

MIN_GREEN = 3
MAX_GREEN = 12
DEFAULT_DURATION = 8


@dataclass
class Vehicle:
    id: str
    route: List[str]
    route_idx: int = 0
    is_emergency: bool = False
    spawn_tick: int = 0
    status: str = STATUS_BACKLOG
    travel_remaining: int = 0
    wait_ticks: int = 0
    consecutive_wait: int = 0
    completed_tick: Optional[int] = None
    last_served_tick: int = -1

    @property
    def current_road_id(self) -> Optional[str]:
        if 0 <= self.route_idx < len(self.route):
            return self.route[self.route_idx]
        return None

    @property
    def next_road_id(self) -> Optional[str]:
        if self.route_idx + 1 < len(self.route):
            return self.route[self.route_idx + 1]
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "route": list(self.route),
            "route_idx": self.route_idx,
            "is_emergency": self.is_emergency,
            "spawn_tick": self.spawn_tick,
            "status": self.status,
            "travel_remaining": self.travel_remaining,
            "wait_ticks": self.wait_ticks,
            "consecutive_wait": self.consecutive_wait,
            "completed_tick": self.completed_tick,
            "last_served_tick": self.last_served_tick,
        }


@dataclass
class Road:
    id: str
    to_intersection: Optional[str]
    axis: str  # "EW" or "NS"
    travel_ticks: int
    capacity: int
    is_exit: bool = False
    base_capacity: int = 0

    def __post_init__(self):
        if self.base_capacity == 0:
            self.base_capacity = self.capacity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "to_intersection": self.to_intersection,
            "axis": self.axis,
            "travel_ticks": self.travel_ticks,
            "capacity": self.capacity,
            "is_exit": self.is_exit,
            "base_capacity": self.base_capacity,
        }


@dataclass
class Intersection:
    id: str
    phase: str = PHASE_EW_GREEN
    remaining: int = DEFAULT_DURATION
    elapsed: int = 0
    duration: int = DEFAULT_DURATION
    target_phase: str = PHASE_EW_GREEN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "phase": self.phase,
            "remaining": self.remaining,
            "elapsed": self.elapsed,
            "duration": self.duration,
            "target_phase": self.target_phase,
        }


@dataclass
class Alert:
    tick: int
    type: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tick": self.tick,
            "type": self.type,
            "message": self.message,
        }


@dataclass
class Metrics:
    queue_area: int = 0
    starvation_events: int = 0
    gridlock_events: int = 0
    invalid_actions: int = 0
    critical_events: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "queue_area": self.queue_area,
            "starvation_events": self.starvation_events,
            "gridlock_events": self.gridlock_events,
            "invalid_actions": self.invalid_actions,
            "critical_events": self.critical_events,
        }


@dataclass
class SimulationState:
    tick: int = 0
    horizon: int = 60
    intersections: Dict[str, Intersection] = field(default_factory=dict)
    roads: Dict[str, Road] = field(default_factory=dict)
    vehicles: Dict[str, Vehicle] = field(default_factory=dict)
    road_queued: Dict[str, List[str]] = field(default_factory=dict)
    road_on_road: Dict[str, List[str]] = field(default_factory=dict)
    road_backlog: Dict[str, List[str]] = field(default_factory=dict)
    alerts: List[Alert] = field(default_factory=list)
    metrics: Metrics = field(default_factory=Metrics)
    gridlock_tracker: Dict[str, int] = field(default_factory=dict)
