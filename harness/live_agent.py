"""Live Agent Session Manager for FlowState Visualizer.

Provides on-the-spot execution of whatever model is configured in .env,
streaming decisions and actions live to the browser visualizer.
"""
import copy
import json
import os
import sys
import threading
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from flowstate_sim.sim import Simulator
from flowstate_sim.models import STATUS_COMPLETED
from flowstate_sim.graph import INTERSECTIONS
from harness.tools import TOOL_DEFINITIONS
from harness.agents import OpenAIClient, MockClient, ToolCall
from harness.tasks import build_task
from harness.calibration import get_calibration_bounds
from harness.verifier import compute_reward, compute_trace_metrics
from harness.runner import SYSTEM_PROMPT, trim_history, parse_fallback_actions, apply_sliding_window


def read_env_file() -> Dict[str, str]:
    """Read .env fresh from disk so model changes take effect immediately."""
    env_path = os.path.join(PROJECT_ROOT, ".env")
    env_vars = {}
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env_vars[k.strip()] = v.strip()
    return env_vars


def extract_trace_from_sim(sim: Simulator) -> Dict[str, Any]:
    """Extract verifiable execution trace for verifier."""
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


def execute_tool_on_sim(sim: Simulator, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch tool call directly to the Simulator."""
    if sim.is_done:
        return {"ok": False, "error": {"code": "EPISODE_OVER", "message": "Episode horizon reached"}}

    if name == "get_traffic_state":
        return {"ok": True, "data": sim.get_traffic_state()}

    elif name == "inspect_intersection":
        iid = args.get("intersection_id")
        if iid not in INTERSECTIONS:
            return {"ok": False, "error": {"code": "UNKNOWN_INTERSECTION", "message": f"Unknown intersection '{iid}'"}}
        inter = sim.state.intersections[iid]
        incoming_roads = {}
        for axis in ("EW", "NS"):
            for rid in sim.network.get_incoming_roads(iid, axis):
                road = sim.state.roads[rid]
                q = sim.state.road_queued[rid]
                oldest_wait = max((sim.state.vehicles[vid].wait_ticks for vid in q), default=0)
                incoming_roads[rid] = {
                    "axis": axis,
                    "queue_len": len(q),
                    "oldest_wait": oldest_wait,
                    "occupancy": sim._get_road_occupancy(rid),
                    "capacity": road.capacity,
                }
        return {
            "ok": True,
            "data": {
                "intersection_id": iid,
                "phase": inter.phase,
                "ticks_remaining": inter.remaining,
                "elapsed": inter.elapsed,
                "duration": inter.duration,
                "target_phase": inter.target_phase,
                "incoming_roads": incoming_roads,
            },
        }

    elif name == "inspect_emergency_route":
        em_veh = None
        for veh in sim.state.vehicles.values():
            if veh.is_emergency and veh.status != STATUS_COMPLETED:
                em_veh = veh
                break
        if em_veh is None:
            return {"ok": True, "data": {"present": False}}
        return {
            "ok": True,
            "data": {
                "present": True,
                "vehicle_id": em_veh.id,
                "current_road": em_veh.current_road_id,
                "status": em_veh.status,
                "route": em_veh.route,
                "route_idx": em_veh.route_idx,
                "wait_ticks": em_veh.wait_ticks,
            },
        }

    elif name == "set_signal":
        from flowstate_sim.signals import SignalManager
        iid = args.get("intersection_id")
        phase = args.get("phase")
        if iid not in INTERSECTIONS:
            return {"ok": False, "error": {"code": "UNKNOWN_INTERSECTION", "message": f"Unknown intersection '{iid}'"}}
        inter = sim.state.intersections[iid]
        ok, res = SignalManager.set_signal(inter, phase)
        if not ok:
            sim.state.metrics.invalid_actions += 1
            return {"ok": False, "error": res}
        return {"ok": True, "data": res}

    elif name == "set_green_duration":
        from flowstate_sim.signals import SignalManager
        iid = args.get("intersection_id")
        ticks = args.get("ticks")
        if iid not in INTERSECTIONS:
            return {"ok": False, "error": {"code": "UNKNOWN_INTERSECTION", "message": f"Unknown intersection '{iid}'"}}
        inter = sim.state.intersections[iid]
        ok, res = SignalManager.set_green_duration(inter, ticks)
        if not ok:
            sim.state.metrics.invalid_actions += 1
            return {"ok": False, "error": res}
        return {"ok": True, "data": res}

    elif name == "advance_time":
        ticks = args.get("ticks")
        if not isinstance(ticks, int) or ticks < 1 or ticks > 10:
            sim.state.metrics.invalid_actions += 1
            return {"ok": False, "error": {"code": "INVALID_TICKS", "message": "ticks must be an integer between 1 and 10"}}
        delta = sim.advance_time(ticks)
        return {"ok": True, "data": delta}

    else:
        sim.state.metrics.invalid_actions += 1
        return {"ok": False, "error": {"code": "UNKNOWN_TOOL", "message": f"Unknown tool '{name}'"}}


class LiveAgentSession:
    """Manages an active, on-the-spot evaluation session with the model in .env."""

    def __init__(self, task_id: str = "light_flow", seed: int = 0):
        self.lock = threading.Lock()
        self.task_id = task_id
        self.seed = seed
        self.sim = Simulator(task_id, seed)
        self.task_instance = build_task(task_id, seed)
        self.bounds = get_calibration_bounds(task_id, seed)

        env_vars = read_env_file()
        self.model = env_vars.get("MODEL", "openai/gpt-oss-120b")
        self.api_key = env_vars.get("API_KEY", "")
        self.base_url = env_vars.get("BASE_URL", "")

        # Select client
        if self.model.startswith("mock/"):
            self.client = MockClient(self.model.split("/", 1)[1])
        else:
            self.client = OpenAIClient(model=self.model, api_key=self.api_key, base_url=self.base_url or None)

        if hasattr(self.client, "start"):
            self.client.start(self.task_instance)

        append_path = os.path.join(PROJECT_ROOT, "inputs", "append.txt")
        append_text = ""
        if os.path.isfile(append_path):
            with open(append_path, "r", encoding="utf-8") as f:
                append_text = f.read().strip()

        system_content = f"{SYSTEM_PROMPT}\n\nTask Instructions:\n{self.task_instance.instructions}"
        if append_text:
            system_content += f"\n\n{append_text}"

        initial_state = self.sim.format_traffic_state_prompt()
        self.messages = [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": (
                    f"The episode has started for task '{task_id}'. Horizon is {self.task_instance.horizon} ticks. Manage traffic using your tools.\n\n"
                    f"{initial_state}"
                ),
            },
        ]
        self.step_count = 0
        self.is_done = False

    def step(self) -> Dict[str, Any]:
        """Execute one live on-the-spot agent decision cycle."""
        with self.lock:
            if self.sim.is_done or self.is_done:
                self.is_done = True
                trace = extract_trace_from_sim(self.sim)
                final_reward = compute_reward(trace, self.bounds)
                return {
                    "ok": True,
                    "is_done": True,
                    "step": self.step_count,
                    "model": self.model,
                    "tick": self.sim.state.tick,
                    "horizon": self.sim.horizon,
                    "ticks_advanced": 0,
                    "thought": "Horizon reached. Simulation complete.",
                    "actions": [],
                    "metrics": self.sim.state.metrics.to_dict(),
                    "reward": final_reward,
                }

            self.step_count += 1
            cycle_actions: List[Dict[str, Any]] = []
            cycle_thoughts: List[str] = []
            ticks_before = self.sim.state.tick
            turns_in_cycle = 0
            max_turns = 2

            while turns_in_cycle < max_turns and not self.sim.is_done:
                turns_in_cycle += 1
                trim_history(self.messages, budget=4000, max_turns=2)
                sent = copy.deepcopy(self.messages)

                try:
                    reply = self.client.complete(sent, TOOL_DEFINITIONS, timeout=90)
                except Exception as exc:
                    return {
                        "ok": False,
                        "error": f"Model call error: {exc}",
                        "step": self.step_count,
                        "model": self.model,
                        "tick": self.sim.state.tick,
                    }

                if reply.text:
                    clean_thought = reply.text.strip()
                    if clean_thought:
                        cycle_thoughts.append(clean_thought)

                raw_calls = reply.tool_calls
                if not raw_calls and reply.text:
                    fallback = parse_fallback_actions(reply.text)
                    raw_calls = [ToolCall(f"fb_{i}", a["name"], json.dumps(a.get("args", {}))) for i, a in enumerate(fallback)]

                if not raw_calls:
                    self.messages.append({"role": "assistant", "content": reply.text or ""})
                    self.messages.append({
                        "role": "user",
                        "content": "No tool call received. Please use tools: advance_time(ticks=3) or set_signal.",
                    })
                    break

                assistant_msg = {
                    "role": "assistant",
                    "content": reply.text,
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.history_arguments()}}
                        for c in raw_calls
                    ],
                }
                self.messages.append(assistant_msg)

                advanced_this_turn = False
                for c in raw_calls[:10]:
                    args, parse_err = c.parse()
                    if parse_err:
                        res = {"ok": False, "error": {"code": "PARSE_ERROR", "message": parse_err}}
                    else:
                        res = execute_tool_on_sim(self.sim, c.name, args)

                    action_info = {"tool": c.name, "args": args or {}, "result": res}
                    cycle_actions.append(action_info)

                    out_str = json.dumps(res)
                    if len(out_str) > 4000:
                        out_str = out_str[:4000] + "..."
                    self.messages.append({"role": "tool", "tool_call_id": c.id, "content": out_str})

                    if c.name == "advance_time" and res.get("ok"):
                        advanced_this_turn = True

                # If time advanced or episode reached end, complete this cycle
                if advanced_this_turn or self.sim.is_done:
                    break

                # If actions were executed but advance_time was omitted, guide the model for turn 2
                if not advanced_this_turn and turns_in_cycle < max_turns and not self.sim.is_done:
                    self.messages.append({
                        "role": "user",
                        "content": "Actions scheduled. You MUST now call advance_time(ticks=3) for signal changes and vehicles to progress.",
                    })

            # Auto-advance fallback: if the cycle ended without advancing time, advance automatically
            # so the simulation clock NEVER deadlocks or wastes API turns.
            if not advanced_this_turn and not self.sim.is_done:
                auto_ticks = 3
                delta = self.sim.advance_time(auto_ticks)
                cycle_actions.append({
                    "tool": "advance_time",
                    "args": {"ticks": auto_ticks},
                    "result": {"ok": True, "data": delta, "auto_fallback": True},
                })

            ticks_advanced = self.sim.state.tick - ticks_before
            self.is_done = self.sim.is_done

            # Automatically inject next traffic state snapshot for the agent's upcoming turn
            if not self.is_done:
                state_prompt = self.sim.format_traffic_state_prompt()
                if self.messages and self.messages[-1].get("role") == "user":
                    self.messages[-1]["content"] += f"\n\n{state_prompt}"
                else:
                    self.messages.append({"role": "user", "content": state_prompt})

            # Calculate current live scores
            trace = extract_trace_from_sim(self.sim)
            if self.is_done:
                reward = compute_reward(trace, self.bounds)
            else:
                # Live score computation during simulation
                reward = self._compute_live_progress_reward(trace)

            return {
                "ok": True,
                "step": self.step_count,
                "model": self.model,
                "thought": " | ".join(cycle_thoughts),
                "actions": cycle_actions,
                "tick": self.sim.state.tick,
                "ticks_advanced": ticks_advanced,
                "is_done": self.is_done,
                "horizon": self.sim.horizon,
                "metrics": self.sim.state.metrics.to_dict(),
                "reward": reward,
            }

    def _compute_live_progress_reward(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        """Compute an accurate in-progress reward score without premature terminal penalties."""
        metrics = trace.get("metrics", {})
        vehicles = trace.get("vehicles", {})
        horizon = trace.get("horizon", 60)
        final_tick = trace.get("final_tick", 0)

        completed_count = sum(1 for v in vehicles.values() if v.get("status") == "completed")
        spawned_count = len(vehicles)
        delays = [v.get("wait_ticks", 0) for v in vehicles.values()]
        avg_delay = (sum(delays) / len(delays)) if delays else 0.0

        p95_wait = 0.0
        if delays:
            s_delays = sorted(delays)
            idx = min(len(s_delays) - 1, int(0.95 * len(s_delays)))
            p95_wait = float(s_delays[idx])

        # Normalize with bounds (bounds are (x_bad, x_good) tuples)
        d_bad, d_good = self.bounds.get("avg_delay", (10.0, 3.0))
        q_bad_base, q_good_base = self.bounds.get("queue_area", (300.0, 100.0))
        c_bad, c_good = self.bounds.get("completion_rate", (0.5, 1.0))
        f_bad, f_good = self.bounds.get("p95_wait", (20.0, 8.0))

        # Delay score
        p_delay = 1.0
        if d_bad > d_good:
            p_delay = max(0.0, min(1.0, (d_bad - avg_delay) / (d_bad - d_good)))

        # Queue score pro-rated by elapsed time
        time_ratio = max(0.1, min(1.0, final_tick / horizon))
        q_bad = q_bad_base * time_ratio
        q_good = q_good_base * time_ratio
        curr_q = float(metrics.get("queue_area", 0))
        p_queue = 1.0
        if q_bad > q_good:
            p_queue = max(0.0, min(1.0, (q_bad - curr_q) / (q_bad - q_good)))

        # Completion relative to spawned
        p_comp = (completed_count / spawned_count) if spawned_count > 0 else 1.0

        # Fairness
        p_fair = 1.0
        if f_bad > f_good:
            p_fair = max(0.0, min(1.0, (f_bad - p95_wait) / (f_bad - f_good)))

        base = 0.35 * p_delay + 0.30 * p_queue + 0.25 * p_comp + 0.10 * p_fair
        return {
            "total": round(base, 4),
            "base": round(base, 4),
            "safety_mult": 1.0,
            "valid_mult": 1.0,
            "components": {
                "delay": round(p_delay, 4),
                "queue": round(p_queue, 4),
                "completion": round(p_comp, 4),
                "fairness": round(p_fair, 4),
            },
            "raw_metrics": {
                "avg_delay": round(avg_delay, 2),
                "queue_area": round(curr_q, 1),
                "completion_rate": round(p_comp, 3),
                "p95_wait": round(p95_wait, 1),
                "critical_events": int(metrics.get("critical_events", 0)),
                "invalid_actions": int(metrics.get("invalid_actions", 0)),
            },
        }
