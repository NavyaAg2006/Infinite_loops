"""Background Runner for Full Live Agent Episodes.

Executes a complete episode in a background thread, dumping logs into a dedicated
agent_runs/ directory (completely separate from Luna's logs in logs/),
and provides status polling so the visualizer can automatically start smooth replay
upon completion.
"""
import copy
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness.live_agent import LiveAgentSession, extract_trace_from_sim
from harness.verifier import compute_reward

AGENT_RUNS_DIR = os.path.join(PROJECT_ROOT, "agent_runs")


class LiveEpisodeRunner:
    """Manages full backend execution of a live agent episode."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.status = "idle"  # "idle", "running", "completed", "error"
        self.run_id = ""
        self.model = ""
        self.task_id = "light_flow"
        self.seed = 0
        self.step = 0
        self.max_steps = 40
        self.tick = 0
        self.horizon = 60
        self.message = "Ready"
        self.steps: List[List[Dict[str, Any]]] = []
        self.summary: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.start_time = 0.0
        self.elapsed_seconds = 0.0

    def start_run(self, task_id: str, seed: int) -> Dict[str, Any]:
        """Start a full episode run in the background if not already running."""
        with self.lock:
            if self.status == "running":
                return {
                    "ok": False,
                    "error": "Another live run is already in progress.",
                    "status": self.status,
                    "run_id": self.run_id,
                    "model": self.model,
                }

            self.status = "running"
            self.task_id = task_id
            self.seed = seed
            self.step = 0
            self.tick = 0
            self.steps = []
            self.summary = None
            self.error = None
            self.start_time = time.time()
            self.elapsed_seconds = 0.0

            timestamp_str = time.strftime("%Y%m%d-%H%M%S")
            self.run_id = f"{timestamp_str}_{task_id}_s{seed}"
            self.message = f"Starting full episode for {task_id} (Seed: {seed})..."

            self.thread = threading.Thread(target=self._run_thread, args=(task_id, seed, self.run_id), daemon=True)
            self.thread.start()

            return {
                "ok": True,
                "status": "running",
                "run_id": self.run_id,
                "task_id": self.task_id,
                "seed": self.seed,
            }

    def _run_thread(self, task_id: str, seed: int, run_id: str):
        """Thread worker executing the full episode."""
        run_dir = os.path.join(AGENT_RUNS_DIR, run_id)
        os.makedirs(run_dir, exist_ok=True)
        episode_log_path = os.path.join(run_dir, "episode.jsonl")
        summary_path = os.path.join(run_dir, "summary.json")

        try:
            session = LiveAgentSession(task_id, seed)
            with self.lock:
                self.model = session.model
                self.horizon = session.sim.horizon
                self.message = f"Connected to {self.model}. Beginning episode execution..."

            log_file = open(episode_log_path, "w", encoding="utf-8", buffering=1)

            step_count = 0
            max_turns = 40

            while not session.sim.is_done and not session.is_done and step_count < max_turns:
                step_count += 1
                with self.lock:
                    self.step = step_count
                    self.elapsed_seconds = round(time.time() - self.start_time, 1)
                    self.message = f"Step {step_count}: querying {self.model} (Tick {session.sim.state.tick}/{session.sim.horizon})..."

                step_res = session.step()

                if not step_res.get("ok"):
                    err_msg = step_res.get("error", "Unknown model step failure")
                    with self.lock:
                        self.status = "error"
                        self.error = err_msg
                        self.message = f"Execution failed at step {step_count}: {err_msg}"
                    log_file.close()
                    return

                # Record actions
                actions_for_replay = []
                for act in step_res.get("actions", []):
                    # We store tools that alter simulator state
                    actions_for_replay.append({"tool": act["tool"], "args": act.get("args", {})})

                with self.lock:
                    self.steps.append(actions_for_replay)
                    self.tick = session.sim.state.tick
                    self.elapsed_seconds = round(time.time() - self.start_time, 1)
                    adv = step_res.get("ticks_advanced", 0)
                    self.message = f"Step {step_count} done: advanced {adv} ticks (Tick {self.tick}/{session.sim.horizon})"

                # Write JSONL log line
                log_entry = {
                    "step": step_count,
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "agent": session.model,
                    "task": task_id,
                    "seed": seed,
                    "parsed_actions": actions_for_replay,
                    "thought": step_res.get("thought", ""),
                    "tick": session.sim.state.tick,
                    "ticks_advanced": step_res.get("ticks_advanced", 0),
                    "reward": step_res.get("reward"),
                    "metrics": step_res.get("metrics"),
                }
                log_file.write(json.dumps(log_entry, default=str) + "\n")

                if session.sim.is_done or session.is_done:
                    break

            log_file.close()

            # Auto-settle remaining ticks to horizon if needed
            while not session.sim.is_done:
                session.sim.tick()

            # Final settlement and verifiable reward evaluation
            trace = extract_trace_from_sim(session.sim)
            final_reward = compute_reward(trace, session.bounds)

            summary_data = {
                "run_id": run_id,
                "model": session.model,
                "task_id": task_id,
                "seed": seed,
                "steps": step_count,
                "final_tick": session.sim.state.tick,
                "horizon": session.sim.horizon,
                "reward": final_reward,
                "raw_metrics": session.sim.state.metrics.to_dict(),
                "duration_seconds": round(time.time() - self.start_time, 1),
                "status": "completed",
            }

            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary_data, f, indent=2)

            with self.lock:
                self.status = "completed"
                self.summary = summary_data
                self.elapsed_seconds = round(time.time() - self.start_time, 1)
                self.message = f"Completed in {self.elapsed_seconds}s! Final Reward: {final_reward['total']:.3f}."

        except Exception as exc:
            with self.lock:
                self.status = "error"
                self.error = str(exc)
                self.message = f"Unexpected runner exception: {exc}"

    def get_status(self) -> Dict[str, Any]:
        """Return the current runner state."""
        with self.lock:
            if self.status == "running" and self.start_time > 0:
                self.elapsed_seconds = round(time.time() - self.start_time, 1)

            data = {
                "ok": True,
                "status": self.status,
                "run_id": self.run_id,
                "model": self.model,
                "task_id": self.task_id,
                "seed": self.seed,
                "step": self.step,
                "max_steps": self.max_steps,
                "tick": self.tick,
                "horizon": self.horizon,
                "message": self.message,
                "elapsed_seconds": self.elapsed_seconds,
                "error": self.error,
            }
            if self.status == "completed":
                data["steps"] = self.steps
                data["summary"] = self.summary
            return data


# Global singleton instance
GLOBAL_LIVE_RUNNER = LiveEpisodeRunner()
