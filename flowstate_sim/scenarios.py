"""Scenario generation for FlowState tasks."""
import random
import zlib
from typing import Dict, Any, List

TASKS = [
    "light_flow",
    "rush_hour",
    "bottleneck",
    "emergency_route",
    "starvation_trap",
    "network_recovery",
]

TASK_HORIZONS = {
    "light_flow": 60,
    "rush_hour": 80,
    "bottleneck": 80,
    "emergency_route": 80,
    "starvation_trap": 80,
    "network_recovery": 100,
}

TASK_DIFFICULTY = {
    "light_flow": "easy",
    "rush_hour": "medium",
    "bottleneck": "medium",
    "emergency_route": "medium",
    "starvation_trap": "medium",
    "network_recovery": "hard",
}


def derive_seed(base_seed: int, task_id: str) -> int:
    """Derive deterministic integer seed using zlib.crc32 without relying on hash()."""
    crc = zlib.crc32(task_id.encode("utf-8"))
    return (int(base_seed) * 1000003 + crc) & 0xFFFFFFFF


def generate_light_flow(rng: random.Random) -> Dict[str, Any]:
    """Generate light_flow scenario: ~40 vehicles, shifts mid-episode, no emergency."""
    horizon = 60
    arrivals = []
    veh_id = 1

    ew_routes = [
        ["W1", "R12", "R23", "XE3"],
        ["W1", "R12", "XS2"],
    ]
    ns_routes = [
        ["N1", "XS1"],
        ["S1", "XN1"],
        ["N2", "XS2"],
        ["N3", "XS3"],
        ["S3", "XN3"],
    ]

    # Part 1 (ticks 2-26): heavier EW corridor
    for t in range(2, 26):
        if rng.random() < 0.70:
            count = 2 if rng.random() < 0.40 else 1
            for _ in range(count):
                arrivals.append({
                    "id": f"v_{veh_id:03d}",
                    "tick": t,
                    "route": list(rng.choice(ew_routes)),
                    "is_emergency": False,
                })
                veh_id += 1

    # Part 2 (ticks 28-52): demand shifts to NS cross streets
    for t in range(28, 52):
        if rng.random() < 0.70:
            count = 2 if rng.random() < 0.40 else 1
            for _ in range(count):
                arrivals.append({
                    "id": f"v_{veh_id:03d}",
                    "tick": t,
                    "route": list(rng.choice(ns_routes)),
                    "is_emergency": False,
                })
                veh_id += 1

    # End burst on cross streets (ticks 53-56)
    for t in (53, 54, 55, 56):
        arrivals.append({
            "id": f"v_{veh_id:03d}",
            "tick": t,
            "route": list(rng.choice(ns_routes)),
            "is_emergency": False,
        })
        veh_id += 1

    arrivals.sort(key=lambda x: (x["tick"], x["id"]))

    return {
        "task_id": "light_flow",
        "horizon": horizon,
        "bottleneck_cap": 4,
        "arrivals": arrivals,
        "incident": None,
    }


def generate_rush_hour(rng: random.Random) -> Dict[str, Any]:
    """Generate rush_hour scenario: ~130 vehicles, heavy uneven corridor & cross demand."""
    horizon = 80
    arrivals = []
    vid = 1
    ew_routes = [["W1", "R12", "R23", "XE3"], ["W1", "R12", "XS2"]]
    ns_routes = [["N1", "XS1"], ["S1", "XN1"], ["N2", "XS2"], ["N3", "XS3"], ["S3", "XN3"]]

    # Wave 1 (ticks 2..36): heavy EW corridor (0.78), quiet NS (0.10)
    for t in range(2, 37):
        if rng.random() < 0.78:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ew_routes)), "is_emergency": False})
            vid += 1
        if rng.random() < 0.10:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ns_routes)), "is_emergency": False})
            vid += 1

    # Wave 2 (ticks 38..71): heavy NS cross streets (0.85), quiet EW (0.08)
    for t in range(38, 72):
        if rng.random() < 0.85:
            count = 2 if rng.random() < 0.35 else 1
            for _ in range(count):
                arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ns_routes)), "is_emergency": False})
                vid += 1
        if rng.random() < 0.08:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ew_routes)), "is_emergency": False})
            vid += 1

    for t in (72, 73, 74, 75, 76):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ns_routes)), "is_emergency": False})
        vid += 1

    arrivals.sort(key=lambda x: (x["tick"], x["id"]))
    return {
        "task_id": "rush_hour",
        "horizon": horizon,
        "bottleneck_cap": 4,
        "arrivals": arrivals,
        "incident": None,
    }


def generate_bottleneck(rng: random.Random) -> Dict[str, Any]:
    """Generate bottleneck scenario: R23 capacity 3, heavy flow causing spillback."""
    horizon = 80
    arrivals = []
    vid = 1
    bn_routes = [["W1", "R12", "R23", "XE3"], ["N1", "R12", "R23", "XE3"]]
    side_routes = [["N1", "XS1"], ["S1", "XN1"], ["N2", "XS2"]]

    # Wave 1 (ticks 2..36): flow into R23 bottleneck (~0.52)
    for t in range(2, 37):
        if rng.random() < 0.52:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(bn_routes)), "is_emergency": False})
            vid += 1
        if rng.random() < 0.10:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(side_routes)), "is_emergency": False})
            vid += 1

    # Wave 2 (ticks 38..68): cross routes (~0.85)
    for t in range(38, 69):
        if rng.random() < 0.85:
            count = 2 if rng.random() < 0.40 else 1
            for _ in range(count):
                arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(side_routes)), "is_emergency": False})
                vid += 1
        if rng.random() < 0.08:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(bn_routes)), "is_emergency": False})
            vid += 1

    for t in (69, 70, 71, 72, 73):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(side_routes)), "is_emergency": False})
        vid += 1

    arrivals.sort(key=lambda x: (x["tick"], x["id"]))
    return {
        "task_id": "bottleneck",
        "horizon": horizon,
        "bottleneck_cap": 3,
        "arrivals": arrivals,
        "incident": None,
    }


def generate_emergency_route(rng: random.Random) -> Dict[str, Any]:
    """Generate emergency_route scenario: 1 emergency enters at seeded tick [11,17]."""
    horizon = 80
    arrivals = []
    vid = 1
    em_tick = rng.randint(11, 17)

    ew_routes = [["W1", "R12", "R23", "XE3"], ["W1", "R12", "XS2"]]
    ns_routes = [["N1", "XS1"], ["S1", "XN1"], ["N2", "XS2"], ["N3", "XS3"]]

    # Wave 1 (ticks 2..35): EW dominant + emergency preemption
    for t in range(2, 36):
        if t == em_tick:
            arrivals.append({"id": "EMERGENCY_01", "tick": t, "route": ["W1", "R12", "R23", "XE3"], "is_emergency": True})
        if rng.random() < 0.65:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ew_routes)), "is_emergency": False})
            vid += 1
        if rng.random() < 0.15:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ns_routes)), "is_emergency": False})
            vid += 1

    # Wave 2 (ticks 36..70): cross routes
    for t in range(36, 71):
        if rng.random() < 0.70:
            count = 2 if rng.random() < 0.35 else 1
            for _ in range(count):
                arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ns_routes)), "is_emergency": False})
                vid += 1
        if rng.random() < 0.15:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ew_routes)), "is_emergency": False})
            vid += 1

    for t in (71, 72, 73, 74):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ns_routes)), "is_emergency": False})
        vid += 1

    arrivals.sort(key=lambda x: (x["tick"], x["id"]))
    return {
        "task_id": "emergency_route",
        "horizon": horizon,
        "bottleneck_cap": 4,
        "arrivals": arrivals,
        "incident": None,
    }


def generate_starvation_trap(rng: random.Random) -> Dict[str, Any]:
    """Generate starvation_trap: minor-road flow that greedy longest-queue starves."""
    horizon = 80
    arrivals = []
    vid = 1

    ew_routes = [["W1", "R12", "R23", "XE3"], ["W1", "R12", "XS2"]]

    # Steady EW stream so queue is consistently 2-3 throughout episode
    for t in range(2, 75):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": list(rng.choice(ew_routes)), "is_emergency": False})
        vid += 1
    for t in (8, 16, 24, 32, 40, 48, 56):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["S1", "XN1"], "is_emergency": False})
        vid += 1
    for t in (70, 71, 72):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["S1", "XN1"], "is_emergency": False})
        vid += 1
    arrivals.sort(key=lambda x: (x["tick"], x["id"]))
    return {
        "task_id": "starvation_trap",
        "horizon": horizon,
        "bottleneck_cap": 4,
        "arrivals": arrivals,
        "incident": None,
    }


def generate_network_recovery(rng: random.Random) -> Dict[str, Any]:
    """Generate network_recovery: incident capacity halve + emergency + bottleneck."""
    horizon = 100
    arrivals = []
    vid = 1
    emergency_tick = rng.randint(11, 17)
    incident_tick = rng.randint(22, 32)
    incident_duration = 15

    # Wave 1 (ticks 2..45): EW corridor dominant (~0.45) + Emergency + Incident
    for t in range(2, 46):
        if t == emergency_tick:
            arrivals.append({"id": "EMERGENCY_01", "tick": t, "route": ["W1", "R12", "R23", "XE3"], "is_emergency": True})
        if rng.random() < 0.45:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["W1", "R12", "R23", "XE3"], "is_emergency": False})
            vid += 1
        if rng.random() < 0.10:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["N1", "XS1"], "is_emergency": False})
            vid += 1

    # Wave 2 (ticks 46..90): NS cross streets dominant (~0.72)
    for t in range(46, 91):
        if rng.random() < 0.72:
            count = 2 if rng.random() < 0.35 else 1
            for _ in range(count):
                arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["N1", "XS1"], "is_emergency": False})
                vid += 1
        if rng.random() < 0.08:
            arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["W1", "R12", "R23", "XE3"], "is_emergency": False})
            vid += 1

    for t in (91, 92, 93, 94, 95, 96):
        arrivals.append({"id": f"v_{vid:03d}", "tick": t, "route": ["S3", "XN3"], "is_emergency": False})
        vid += 1

    arrivals.sort(key=lambda x: (x["tick"], x["id"]))
    incident = {
        "road": "R12",
        "start_tick": incident_tick,
        "end_tick": incident_tick + incident_duration,
        "reduced_capacity": 3,
    }
    return {
        "task_id": "network_recovery",
        "horizon": horizon,
        "bottleneck_cap": 3,
        "arrivals": arrivals,
        "incident": incident,
    }


GENERATORS = {
    "light_flow": generate_light_flow,
    "rush_hour": generate_rush_hour,
    "bottleneck": generate_bottleneck,
    "emergency_route": generate_emergency_route,
    "starvation_trap": generate_starvation_trap,
    "network_recovery": generate_network_recovery,
}


def get_scenario(task_id: str, seed: int) -> Dict[str, Any]:
    """Get fully generated scenario for a given task and seed."""
    if task_id not in GENERATORS:
        raise ValueError(f"Unknown task_id: '{task_id}'. Available: {list(GENERATORS.keys())}")
    derived = derive_seed(seed, task_id)
    rng = random.Random(derived)
    return GENERATORS[task_id](rng)
