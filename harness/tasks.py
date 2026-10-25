"""FlowState tasks definitions, horizons, difficulties, and instructions."""
from dataclasses import dataclass
from typing import Dict, Any

from flowstate_sim.scenarios import (
    TASKS as SCENARIO_TASKS,
    TASK_HORIZONS,
    TASK_DIFFICULTY,
    get_scenario,
)

DEMO_TASK = "light_flow"
TASKS = list(SCENARIO_TASKS)


@dataclass
class TaskInstance:
    task_id: str
    title: str
    difficulty: str
    horizon: int
    instructions: str


TASK_TITLES = {
    "light_flow": "Corridor Demand Shift (DEMO)",
    "rush_hour": "Peak Urban Rush Hour",
    "bottleneck": "Bottleneck Capacity Management",
    "emergency_route": "Emergency Vehicle Preemption",
    "starvation_trap": "Fairness and Starvation Avoidance",
    "network_recovery": "Incident and Network Recovery",
}

TASK_DESCRIPTIONS = {
    "light_flow": (
        "Manage traffic across 3 intersections (I1, I2, I3) over a horizon of 60 ticks. "
        "Demand initially concentrates on the east-west corridor before shifting to cross streets mid-episode. "
        "Observe queue lengths using get_traffic_state and inspect_intersection, and schedule phase changes "
        "with set_signal or configure durations with set_green_duration. Advance simulation time using advance_time. "
        "Remember: unfinished vehicles and excessive delays severely penalize your score. "
        "The episode runs to the full horizon regardless of when tools are called."
    ),
    "rush_hour": (
        "Coordinate heavy peak traffic (~130 vehicles) across 3 intersections over a horizon of 80 ticks. "
        "Traffic surges unevenly between the main arterial corridor and cross streets. "
        "Prevent spillback by coordinating signals along the corridor and balancing cross-street queues. "
        "High average delay, large queue areas, and unfinished vehicles reduce your reward. "
        "The simulation advances to tick 80 upon completion."
    ),
    "bottleneck": (
        "Control traffic over an 80-tick horizon where road R23 (between I2 and I3) has a constrained capacity of 3 vehicles. "
        "Heavy corridor traffic entering R23 can trigger rapid spillback, blocking upstream intersection I1. "
        "Check downstream occupancy before releasing vehicles into R23, and prioritize I3 green to drain the bottleneck. "
        "Gridlocks and unfinished vehicles severely penalize your score."
    ),
    "emergency_route": (
        "Navigate network traffic over 80 ticks while safely expediting an emergency vehicle traveling to the hospital (XE3). "
        "The emergency vehicle enters at a seeded tick [10..25] along W1 and must cross I1, I2, and I3. "
        "Use inspect_emergency_route to track its approach. Emergency travel time is heavily weighted; "
        "failure of the emergency vehicle to arrive before the horizon caps total reward at 0.35."
    ),
    "starvation_trap": (
        "Manage traffic over 80 ticks featuring continuous arterial corridor flow alongside sparse minor-road arrivals. "
        "A naive greedy policy that only serves the longest queue will permanently starve minor road vehicles. "
        "Any vehicle waiting 30 or more consecutive ticks triggers a critical starvation penalty. "
        "Ensure fairness by serving minor approaches before wait times become critical."
    ),
    "network_recovery": (
        "Manage an 80-to-100 tick emergency scenario featuring a temporary incident and an active emergency vehicle. "
        "During the episode, road R12 capacity drops by 50% for 15 ticks due to an incident, announced via system alerts. "
        "Simultaneously, an emergency vehicle requires priority clearance to the hospital exit XE3. "
        "Mitigate spillback, prioritize emergency travel, and restore corridor flow."
    ),
}


def build_task(task_id: str, seed: int = 0) -> TaskInstance:
    """Build task instance with metadata and instructions."""
    if task_id not in TASK_HORIZONS:
        raise ValueError(f"Unknown task_id '{task_id}'. Valid: {TASKS}")

    return TaskInstance(
        task_id=task_id,
        title=TASK_TITLES.get(task_id, task_id),
        difficulty=TASK_DIFFICULTY.get(task_id, "medium"),
        horizon=TASK_HORIZONS[task_id],
        instructions=TASK_DESCRIPTIONS.get(task_id, ""),
    )
