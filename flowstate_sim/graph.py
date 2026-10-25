"""Network topology definition for FlowState."""
from typing import Dict, List, Tuple
from .models import Road, Intersection, DEFAULT_DURATION, PHASE_EW_GREEN

INTERSECTIONS = ["I1", "I2", "I3"]
# Service order as specified in §2.3: I3, I2, I1
SERVICE_ORDER = ["I3", "I2", "I1"]

# Routes specified in §2.2
ROUTES = [
    ["W1", "R12", "R23", "XE3"],
    ["W1", "R12", "XS2"],
    ["N1", "XS1"],
    ["S1", "XN1"],
    ["N2", "XS2"],
    ["N3", "XS3"],
    ["S3", "XN3"],
    ["N1", "R12", "R23", "XE3"],
]


class Network:
    def __init__(
        self,
        roads: Dict[str, Road],
        intersections: Dict[str, Intersection],
        incoming_by_intersection_axis: Dict[Tuple[str, str], List[str]],
    ):
        self.roads = roads
        self.intersections = intersections
        self.incoming_by_intersection_axis = incoming_by_intersection_axis

    def get_incoming_roads(self, intersection_id: str, axis: str) -> List[str]:
        return self.incoming_by_intersection_axis.get((intersection_id, axis), [])


def build_network(bottleneck_cap: int = 4) -> Network:
    """Build the standard 3-intersection FlowState network."""
    roads = {
        # Internal & entry roads
        "W1": Road(id="W1", to_intersection="I1", axis="EW", travel_ticks=1, capacity=8),
        "R12": Road(id="R12", to_intersection="I2", axis="EW", travel_ticks=2, capacity=6),
        "R23": Road(id="R23", to_intersection="I3", axis="EW", travel_ticks=2, capacity=bottleneck_cap),
        "N1": Road(id="N1", to_intersection="I1", axis="NS", travel_ticks=1, capacity=6),
        "S1": Road(id="S1", to_intersection="I1", axis="NS", travel_ticks=1, capacity=6),
        "N2": Road(id="N2", to_intersection="I2", axis="NS", travel_ticks=1, capacity=6),
        "N3": Road(id="N3", to_intersection="I3", axis="NS", travel_ticks=1, capacity=6),
        "S3": Road(id="S3", to_intersection="I3", axis="NS", travel_ticks=1, capacity=6),
        # Exit roads (unlimited capacity)
        "XS1": Road(id="XS1", to_intersection=None, axis="NS", travel_ticks=1, capacity=100000, is_exit=True),
        "XN1": Road(id="XN1", to_intersection=None, axis="NS", travel_ticks=1, capacity=100000, is_exit=True),
        "XS2": Road(id="XS2", to_intersection=None, axis="NS", travel_ticks=1, capacity=100000, is_exit=True),
        "XS3": Road(id="XS3", to_intersection=None, axis="NS", travel_ticks=1, capacity=100000, is_exit=True),
        "XN3": Road(id="XN3", to_intersection=None, axis="NS", travel_ticks=1, capacity=100000, is_exit=True),
        "XE3": Road(id="XE3", to_intersection=None, axis="EW", travel_ticks=1, capacity=100000, is_exit=True),
    }

    intersections = {
        iid: Intersection(
            id=iid,
            phase=PHASE_EW_GREEN,
            remaining=DEFAULT_DURATION,
            elapsed=0,
            duration=DEFAULT_DURATION,
            target_phase=PHASE_EW_GREEN,
        )
        for iid in INTERSECTIONS
    }

    incoming_by_intersection_axis = {
        ("I1", "EW"): ["W1"],
        ("I1", "NS"): ["N1", "S1"],
        ("I2", "EW"): ["R12"],
        ("I2", "NS"): ["N2"],
        ("I3", "EW"): ["R23"],
        ("I3", "NS"): ["N3", "S3"],
    }

    return Network(roads, intersections, incoming_by_intersection_axis)
