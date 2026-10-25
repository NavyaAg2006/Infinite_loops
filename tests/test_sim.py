"""Unit tests for FlowState simulator core."""
import pytest
from flowstate_sim.sim import Simulator
from flowstate_sim.models import (
    STATUS_BACKLOG,
    STATUS_ON_ROAD,
    STATUS_QUEUED,
    STATUS_COMPLETED,
    PHASE_ALL_RED,
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    MIN_GREEN,
    MAX_GREEN,
)
from flowstate_sim.signals import SignalManager


def test_determinism_same_seed():
    """Same task and seed produces identical state hash and trajectory."""
    sim1 = Simulator("light_flow", 42)
    sim2 = Simulator("light_flow", 42)

    assert sim1.get_state_hash() == sim2.get_state_hash()

    for _ in range(30):
        sim1.tick()
        sim2.tick()
        assert sim1.get_state_hash() == sim2.get_state_hash()


def test_determinism_different_seed():
    """Different seeds produce different hashes."""
    sim1 = Simulator("light_flow", 1)
    sim2 = Simulator("light_flow", 2)
    assert sim1.get_state_hash() != sim2.get_state_hash()


def test_determinism_different_task():
    """Different tasks with same seed produce different hashes."""
    sim1 = Simulator("light_flow", 10)
    sim2 = Simulator("rush_hour", 10)
    assert sim1.get_state_hash() != sim2.get_state_hash()


def test_headless_default_plan_run():
    """Headless default-plan episode runs to horizon."""
    sim = Simulator("light_flow", 0)
    assert sim.state.tick == 0
    assert not sim.is_done

    while not sim.is_done:
        sim.advance_time(10)

    assert sim.state.tick == sim.horizon
    assert sim.is_done
    # Ensure some vehicles completed
    completed = [v for v in sim.state.vehicles.values() if v.status == STATUS_COMPLETED]
    assert len(completed) > 0


def test_vehicle_statuses_mutually_exclusive():
    """Each vehicle is in exactly one of the 4 valid statuses."""
    sim = Simulator("light_flow", 0)
    for _ in range(sim.horizon):
        sim.tick()
        for vid, veh in sim.state.vehicles.items():
            assert veh.status in (STATUS_BACKLOG, STATUS_ON_ROAD, STATUS_QUEUED, STATUS_COMPLETED)
            in_backlog = vid in sim.state.road_backlog.get(veh.current_road_id or "", [])
            in_on_road = vid in sim.state.road_on_road.get(veh.current_road_id or "", [])
            in_queued = vid in sim.state.road_queued.get(veh.current_road_id or "", [])

            if veh.status == STATUS_BACKLOG:
                assert in_backlog and not in_on_road and not in_queued
            elif veh.status == STATUS_ON_ROAD:
                assert in_on_road and not in_backlog and not in_queued
            elif veh.status == STATUS_QUEUED:
                assert in_queued and not in_backlog and not in_on_road
            elif veh.status == STATUS_COMPLETED:
                assert not in_backlog and not in_on_road and not in_queued


def test_capacity_blocks_release():
    """Vehicles cannot enter a road if occupancy >= capacity."""
    sim = Simulator("bottleneck", 0)
    # R23 has capacity 3 in bottleneck
    r23 = sim.state.roads["R23"]
    assert r23.capacity == 3

    for _ in range(sim.horizon):
        sim.tick()
        occ = len(sim.state.road_on_road["R23"]) + len(sim.state.road_queued["R23"])
        assert occ <= r23.capacity


def test_vehicle_served_at_most_once_per_tick():
    """A vehicle cannot cross multiple intersections in the same tick."""
    sim = Simulator("light_flow", 5)
    for _ in range(sim.horizon):
        sim.tick()
        for veh in sim.state.vehicles.values():
            if veh.last_served_tick == sim.state.tick - 1:
                # If served in this tick, it must be on_road on next road with travel_remaining > 0
                assert veh.status in (STATUS_ON_ROAD, STATUS_COMPLETED)


def test_signal_min_green_enforcement():
    """Switching signal before min_green returns MIN_GREEN_NOT_ELAPSED."""
    sim = Simulator("light_flow", 0)
    inter = sim.state.intersections["I1"]
    assert inter.phase == PHASE_EW_GREEN
    assert inter.elapsed == 0

    ok, res = SignalManager.set_signal(inter, PHASE_NS_GREEN)
    assert not ok
    assert res["code"] == "MIN_GREEN_NOT_ELAPSED"

    # Advance until min_green
    for _ in range(MIN_GREEN):
        sim.tick()

    assert inter.elapsed >= MIN_GREEN
    ok, res = SignalManager.set_signal(inter, PHASE_NS_GREEN)
    assert ok
    assert res["effect"] == "scheduled"
    assert inter.phase == PHASE_ALL_RED
    assert inter.target_phase == PHASE_NS_GREEN


def test_all_red_lost_time():
    """Phase switch goes through 1 tick of ALL_RED lost time."""
    sim = Simulator("light_flow", 0)
    for _ in range(MIN_GREEN):
        sim.tick()

    inter = sim.state.intersections["I1"]
    SignalManager.set_signal(inter, PHASE_NS_GREEN)
    assert inter.phase == PHASE_ALL_RED

    # Advance 1 tick
    sim.tick()
    # Now it should have transitioned to NS_GREEN
    assert inter.phase == PHASE_NS_GREEN
    assert inter.elapsed == 0


def test_emergency_joins_queue_front():
    """Emergency vehicle joins at front of road queue."""
    sim = Simulator("emergency_route", 0)
    # Find emergency vehicle
    em_id = sim._emergency_id
    assert em_id is not None

    while not sim.is_done:
        sim.tick()
        em_veh = sim.state.vehicles.get(em_id)
        if em_veh and em_veh.status == STATUS_QUEUED:
            q = sim.state.road_queued[em_veh.current_road_id]
            assert q[0] == em_id
            break
