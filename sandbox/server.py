"""Sandbox HTTP service for FlowState traffic environment."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Any, Optional

# Ensure flowstate_sim is importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for path in (CURRENT_DIR, PARENT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from flowstate_sim.sim import Simulator
from flowstate_sim.signals import SignalManager
from flowstate_sim.models import (
    STATUS_BACKLOG,
    STATUS_ON_ROAD,
    STATUS_QUEUED,
    STATUS_COMPLETED,
    MIN_GREEN,
    MAX_GREEN,
)
from flowstate_sim.graph import INTERSECTIONS

PORT = int(os.environ.get("PORT", "8000"))
SIM_LOCK = threading.Lock()

# Simulator session state
CURRENT_SIM: Optional[Simulator] = None
TRACE_TOKEN: Optional[str] = None
INITIAL_STATE_HASH: Optional[str] = None
CURRENT_LIVE_SESSION: Optional[Any] = None


def make_envelope(ok: bool, data: Any = None, error: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    return {"ok": ok, "data": data, "error": error}


def validate_args(expected: Dict[str, type], args: Any) -> Optional[Dict[str, str]]:
    if not isinstance(args, dict):
        return {"code": "INVALID_ARGUMENT", "message": "Arguments must be a JSON object"}
    extra = set(args.keys()) - set(expected.keys())
    if extra:
        return {"code": "INVALID_ARGUMENT", "message": f"Unexpected argument(s): {', '.join(sorted(extra))}"}
    for key, expected_type in expected.items():
        if key not in args:
            return {"code": "MISSING_ARGUMENT", "message": f"Missing required argument: '{key}'"}
        val = args[key]
        if expected_type is int:
            if not isinstance(val, int) or isinstance(val, bool):
                return {"code": "TYPE_ERROR", "message": f"Argument '{key}' must be an integer"}
        elif not isinstance(val, expected_type):
            return {"code": "TYPE_ERROR", "message": f"Argument '{key}' must be of type {expected_type.__name__}"}
    return None


def execute_get_traffic_state(sim: Simulator, args: Dict[str, Any]) -> Dict[str, Any]:
    err = validate_args({}, args)
    if err:
        return make_envelope(False, error=err)
    return make_envelope(True, data=sim.get_traffic_state())



def execute_inspect_intersection(sim: Simulator, args: Dict[str, Any]) -> Dict[str, Any]:
    err = validate_args({"intersection_id": str}, args)
    if err:
        return make_envelope(False, error=err)

    iid = args["intersection_id"]
    if iid not in INTERSECTIONS:
        return make_envelope(
            False,
            error={
                "code": "UNKNOWN_INTERSECTION",
                "message": f"Unknown intersection '{iid}'. Valid: {INTERSECTIONS}",
            },
        )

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

    data = {
        "intersection_id": iid,
        "phase": inter.phase,
        "ticks_remaining": inter.remaining,
        "elapsed": inter.elapsed,
        "duration": inter.duration,
        "target_phase": inter.target_phase,
        "incoming_roads": incoming_roads,
    }
    return make_envelope(True, data=data)


def execute_set_signal(sim: Simulator, args: Dict[str, Any]) -> Dict[str, Any]:
    err = validate_args({"intersection_id": str, "phase": str}, args)
    if err:
        return make_envelope(False, error=err)

    iid = args["intersection_id"]
    phase = args["phase"]

    if iid not in INTERSECTIONS:
        return make_envelope(
            False,
            error={"code": "UNKNOWN_INTERSECTION", "message": f"Unknown intersection '{iid}'"},
        )

    inter = sim.state.intersections[iid]
    ok, res = SignalManager.set_signal(inter, phase)
    if not ok:
        return make_envelope(False, error=res)
    return make_envelope(True, data=res)


def execute_set_green_duration(sim: Simulator, args: Dict[str, Any]) -> Dict[str, Any]:
    err = validate_args({"intersection_id": str, "ticks": int}, args)
    if err:
        return make_envelope(False, error=err)

    iid = args["intersection_id"]
    ticks = args["ticks"]

    if iid not in INTERSECTIONS:
        return make_envelope(
            False,
            error={"code": "UNKNOWN_INTERSECTION", "message": f"Unknown intersection '{iid}'"},
        )

    inter = sim.state.intersections[iid]
    ok, res = SignalManager.set_green_duration(inter, ticks)
    if not ok:
        return make_envelope(False, error=res)
    return make_envelope(True, data=res)


def execute_inspect_emergency_route(sim: Simulator, args: Dict[str, Any]) -> Dict[str, Any]:
    err = validate_args({}, args)
    if err:
        return make_envelope(False, error=err)

    # Find emergency vehicle
    em_veh = None
    for veh in sim.state.vehicles.values():
        if veh.is_emergency and veh.status != STATUS_COMPLETED:
            em_veh = veh
            break

    if em_veh is None:
        return make_envelope(True, data={"present": False})

    data = {
        "present": True,
        "vehicle_id": em_veh.id,
        "current_road": em_veh.current_road_id,
        "status": em_veh.status,
        "route": em_veh.route,
        "route_idx": em_veh.route_idx,
        "wait_ticks": em_veh.wait_ticks,
    }
    return make_envelope(True, data=data)


def execute_advance_time(sim: Simulator, args: Dict[str, Any]) -> Dict[str, Any]:
    err = validate_args({"ticks": int}, args)
    if err:
        return make_envelope(False, error=err)

    ticks = args["ticks"]
    if ticks < 1 or ticks > 10:
        return make_envelope(
            False,
            error={
                "code": "INVALID_TICKS",
                "message": f"ticks must be between 1 and 10, got {ticks}",
            },
        )

    delta = sim.advance_time(ticks)
    return make_envelope(True, data=delta)


TOOL_EXECUTORS = {
    "get_traffic_state": execute_get_traffic_state,
    "inspect_intersection": execute_inspect_intersection,
    "set_signal": execute_set_signal,
    "set_green_duration": execute_set_green_duration,
    "inspect_emergency_route": execute_inspect_emergency_route,
    "advance_time": execute_advance_time,
}


def dispatch_tool(body: Dict[str, Any]) -> Dict[str, Any]:
    global CURRENT_SIM
    if CURRENT_SIM is None:
        return make_envelope(False, error={"code": "NOT_INITIALIZED", "message": "Simulation not initialized"})

    if CURRENT_SIM.is_done:
        return make_envelope(False, error={"code": "EPISODE_OVER", "message": "Episode horizon reached"})

    name = body.get("name")
    args = body.get("args", {})

    if not isinstance(name, str) or name not in TOOL_EXECUTORS:
        CURRENT_SIM.state.metrics.invalid_actions += 1
        return make_envelope(
            False,
            error={"code": "UNKNOWN_TOOL", "message": f"Unknown tool '{name}'. Valid: {list(TOOL_EXECUTORS.keys())}"},
        )

    executor = TOOL_EXECUTORS[name]
    res = executor(CURRENT_SIM, args)
    if not res.get("ok"):
        CURRENT_SIM.state.metrics.invalid_actions += 1

    return res


def extract_trace(sim: Simulator) -> Dict[str, Any]:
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


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: Any, content_type: str = "application/json"):
        if isinstance(payload, bytes):
            data = payload
        elif isinstance(payload, str):
            data = payload.encode("utf-8")
        else:
            data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/visualizer.html"):
            vis_path = os.path.join(PARENT_DIR, "visualizer.html")
            if os.path.isfile(vis_path):
                with open(vis_path, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            else:
                self._send(404, {"error": "visualizer.html not found"})
        elif self.path == "/health":
            self._send(200, {"ok": True})
        elif self.path in ("/api/live_agent_status", "/api/live_agent/status"):
            from harness.live_runner import GLOBAL_LIVE_RUNNER
            self._send(200, GLOBAL_LIVE_RUNNER.get_status())
        elif self.path == "/api/env":
            env_file = os.path.join(PARENT_DIR, ".env")
            env_data = {}
            if os.path.isfile(env_file):
                with open(env_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            env_data[k.strip()] = v.strip()
            self._send(200, {
                "ok": True,
                "model": env_data.get("MODEL", "openai/gpt-oss-120b"),
                "task_id": env_data.get("TASK_ID", "light_flow"),
                "mode": env_data.get("MODE", "full"),
                "seed": env_data.get("SEED", "0"),
                "base_url": env_data.get("BASE_URL", "")
            })
        elif self.path.startswith("/api/latest_run"):
            task_param = None
            if "?" in self.path:
                query = self.path.split("?", 1)[1]
                for part in query.split("&"):
                    if part.startswith("task="):
                        task_param = part.split("=", 1)[1]

            logs_dir = os.path.join(PARENT_DIR, "logs")
            if not os.path.isdir(logs_dir):
                self._send(200, {"ok": False, "error": "No logs directory found"})
                return

            dirs = sorted([d for d in os.listdir(logs_dir) if os.path.isdir(os.path.join(logs_dir, d))], reverse=True)
            target_file = None
            target_run_id = None
            for d in dirs:
                run_path = os.path.join(logs_dir, d)
                candidates = []
                if task_param:
                    candidates.append(os.path.join(run_path, f"episode-{task_param}.jsonl"))
                candidates.append(os.path.join(run_path, "episode.jsonl"))
                for c in candidates:
                    if os.path.isfile(c) and os.path.getsize(c) > 0:
                        target_file = c
                        target_run_id = d
                        break
                if target_file:
                    break

            if not target_file:
                self._send(200, {"ok": False, "error": "No run logs found in logs/"})
                return

            steps = []
            model_name = None
            task_name = task_param
            try:
                with open(target_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            entry = json.loads(line)
                            if not model_name and "model_output_raw" in entry:
                                try:
                                    raw_out = json.loads(entry["model_output_raw"])
                                    model_name = raw_out.get("model")
                                except Exception:
                                    pass
                            if not task_name and "task" in entry:
                                task_name = entry["task"]
                            if "parsed_actions" in entry:
                                steps.append(entry["parsed_actions"])
            except Exception as e:
                self._send(500, {"ok": False, "error": f"Failed reading log: {e}"})
                return

            summary_file = os.path.join(logs_dir, target_run_id, "summary.json")
            summary = None
            if os.path.isfile(summary_file):
                try:
                    with open(summary_file, "r", encoding="utf-8") as f:
                        summary = json.load(f)
                        if not model_name and "model" in summary:
                            model_name = summary["model"]
                except Exception:
                    pass

            self._send(200, {
                "ok": True,
                "run_id": target_run_id,
                "model": model_name or "Active Agent",
                "task": task_name,
                "steps": steps,
                "step_count": len(steps),
                "is_completed": summary is not None
            })
        elif self.path == "/state":
            with SIM_LOCK:
                if CURRENT_SIM is None:
                    self._send(200, {"ok": False, "error": "not initialized"})
                else:
                    self._send(
                        200,
                        {
                            "ok": True,
                            "tick": CURRENT_SIM.state.tick,
                            "is_done": CURRENT_SIM.is_done,
                            "state_hash": CURRENT_SIM.get_state_hash(),
                            "traffic_state": CURRENT_SIM.get_traffic_state(),
                        },
                    )
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        global CURRENT_SIM, TRACE_TOKEN, INITIAL_STATE_HASH, CURRENT_LIVE_SESSION
        length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw_body.decode("utf-8") or "{}")
        except Exception as exc:
            self._send(400, {"error": f"Invalid JSON body: {exc}"})
            return

        # Live Agent Endpoints (On-the-spot LLM execution)
        if self.path in ("/api/live_agent_reset", "/api/live_agent/reset"):
            from harness.live_agent import LiveAgentSession
            task_id = body.get("task_id", "light_flow")
            seed = int(body.get("seed", 0))
            CURRENT_LIVE_SESSION = LiveAgentSession(task_id, seed)
            self._send(
                200,
                {
                    "ok": True,
                    "model": CURRENT_LIVE_SESSION.model,
                    "task_id": CURRENT_LIVE_SESSION.task_id,
                    "seed": CURRENT_LIVE_SESSION.seed,
                    "horizon": CURRENT_LIVE_SESSION.sim.horizon,
                    "tick": CURRENT_LIVE_SESSION.sim.state.tick,
                },
            )
            return

        elif self.path in ("/api/live_agent_step", "/api/live_agent/step"):
            from harness.live_agent import LiveAgentSession
            task_id = body.get("task_id", "light_flow")
            seed = int(body.get("seed", 0))
            if CURRENT_LIVE_SESSION is None or CURRENT_LIVE_SESSION.task_id != task_id or CURRENT_LIVE_SESSION.seed != seed:
                CURRENT_LIVE_SESSION = LiveAgentSession(task_id, seed)

            step_res = CURRENT_LIVE_SESSION.step()
            self._send(200, step_res)
            return

        elif self.path in ("/api/live_agent_run_full", "/api/live_agent/run_full"):
            from harness.live_runner import GLOBAL_LIVE_RUNNER
            task_id = body.get("task_id", "light_flow")
            seed = int(body.get("seed", 0))
            run_res = GLOBAL_LIVE_RUNNER.start_run(task_id, seed)
            self._send(200, run_res)
            return

        with SIM_LOCK:
            if self.path == "/reset":
                task_id = body.get("task_id", "light_flow")
                seed = int(body.get("seed", 0))
                TRACE_TOKEN = body.get("trace_token")

                CURRENT_SIM = Simulator(task_id, seed)
                INITIAL_STATE_HASH = CURRENT_SIM.get_state_hash()
                self._send(
                    200,
                    {
                        "ok": True,
                        "task_id": task_id,
                        "seed": seed,
                        "state_hash": INITIAL_STATE_HASH,
                        "horizon": CURRENT_SIM.horizon,
                    },
                )

            elif self.path == "/tool":
                result = dispatch_tool(body)
                self._send(200, result)

            elif self.path == "/finish":
                if CURRENT_SIM is None:
                    self._send(400, {"error": "Not initialized"})
                    return
                # Settle: play remaining ticks automatically with auto-cycling
                settled_ticks = 0
                while not CURRENT_SIM.is_done:
                    CURRENT_SIM.tick()
                    settled_ticks += 1
                self._send(
                    200,
                    {
                        "ok": True,
                        "settled_ticks": settled_ticks,
                        "final_tick": CURRENT_SIM.state.tick,
                        "state_hash": CURRENT_SIM.get_state_hash(),
                    },
                )

            elif self.path == "/trace":
                token = body.get("trace_token")
                if not TRACE_TOKEN or token != TRACE_TOKEN:
                    self._send(403, {"error": "Unauthorized: invalid or missing trace token"})
                    return
                if CURRENT_SIM is None:
                    self._send(400, {"error": "Not initialized"})
                    return
                trace = extract_trace(CURRENT_SIM)
                self._send(200, {"ok": True, "trace": trace})

            else:
                self._send(404, {"error": "not found"})


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"sandbox listening on :{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
