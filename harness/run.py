"""Entry point. One command runs everything:

    docker compose up --build --abort-on-container-exit --exit-code-from harness

Order of events:
    1. build the images and start the sandbox          (docker compose)
    2. oracle check   reference solution must score full marks
    3. no-op check    an agent that gives up must score about zero
    4. model run      only if both checks passed

MODE=full runs TASK_ID; MODE=all runs every task in turn; MODE=baselines stops after the checks.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

from .agents import make_client, noop_actions, oracle_actions
from .env import Env, PASS_SCORE
from .runner import JsonlLog, Limits, now, run_episode, run_scripted
from .tasks import DEMO_TASK, TASKS, build_task

ORACLE_MIN = PASS_SCORE      # reference solution must reach this
NOOP_MAX = 0.05              # no-op agent must stay at or below this
MODES = ("full", "all", "baselines")
GATE_BUDGET_SECONDS = 120    # oracle + no-op for one task; build gets 3 min, so 5 min in total


def load_dotenv_if_present():
    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_dotenv_if_present()


def setting(name, default=""):
    return os.environ.get(name, default) or default


def wait_for_sandbox(url, seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if requests.get(url + "/health", timeout=2).ok:
                return
        except requests.RequestException:
            time.sleep(1)
    raise RuntimeError(f"sandbox at {url} did not become ready")


def run_gate(env, task_ids, seed, log_path):
    """Oracle first, then no-op, for each task. Returns (passed, rows)."""
    log = JsonlLog(log_path)
    rows = []
    print("\n== Checks before the model run ==", flush=True)
    for task_id in task_ids:
        task = build_task(task_id, seed)
        oracle = run_scripted(env, task_id, seed, oracle_actions(task), "oracle", log)["total"]
        noop = run_scripted(env, task_id, seed, noop_actions(task), "noop", log)["total"]
        row = {"task": task_id, "difficulty": task.difficulty, "oracle": oracle, "noop": noop,
               "oracle_ok": oracle >= ORACLE_MIN, "noop_ok": noop <= NOOP_MAX}
        rows.append(row)
        print(f"{task_id:<18} oracle {oracle:.2f} {'PASS' if row['oracle_ok'] else 'FAIL'}   "
              f"no-op {noop:.2f} {'PASS' if row['noop_ok'] else 'FAIL'}", flush=True)
    log.close()
    return all(r["oracle_ok"] and r["noop_ok"] for r in rows), rows


INPUTS = Path("inputs")


def load_append(name):
    """Return (text, info) for the extra system-prompt instructions, or raise ValueError.

    APPEND_FILE names a file inside inputs/ (the only host folder mounted into the harness).
    When it is unset, inputs/append.txt is used if present. A file that is named but missing,
    empty or unreadable is an error rather than a silent no-op: a run that quietly went
    ahead without its instructions would look valid when it wasn't.
    """
    explicit = bool(name)
    name = name or "append.txt"
    for prefix in ("./inputs/", "inputs/", ".\\inputs\\", "inputs\\"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    path = (INPUTS / name).resolve()
    if INPUTS.resolve() not in path.parents:
        raise ValueError(f"APPEND_FILE must be a file inside inputs/, got '{name}'")
    if not path.is_file():
        if explicit:
            raise ValueError(f"APPEND_FILE inputs/{name} not found; put the file in the inputs/ folder")
        return "", None
    try:
        # utf-8-sig drops a BOM added by Windows editors; the rest is kept byte for byte
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"APPEND_FILE inputs/{name} is not UTF-8 text ({exc.reason})")
    if not text.strip():
        if explicit:
            raise ValueError(f"APPEND_FILE inputs/{name} is empty")
        return "", None
    info = {"file": f"inputs/{name}", "chars": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return text, info


def main():
    url = setting("SANDBOX_URL", "http://sandbox:8000")
    model, api_key, base_url = setting("MODEL", "mock/solver"), setting("API_KEY"), setting("BASE_URL") or None
    task_id, mode = setting("TASK_ID", DEMO_TASK), setting("MODE", "full")
    seed = int(setting("SEED", "0"))
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = Path("logs") / run_id
    out.mkdir(parents=True, exist_ok=True)
    limits = Limits(max_steps=int(setting("MAX_STEPS", "40")), max_seconds=int(setting("MAX_SECONDS", "600")))

    if mode not in MODES:
        print(f"unknown MODE '{mode}'. Available: {', '.join(MODES)}")
        return 3
    if mode == "full" and task_id not in TASKS:
        print(f"unknown TASK_ID '{task_id}'. Available: {', '.join(TASKS)}")
        return 3
    try:
        client = None if mode == "baselines" else make_client(model, api_key, base_url, int(setting("MAX_TOKENS", "0")) or None)
    except ValueError as exc:
        print(f"configuration error: {exc}")
        return 3
    try:
        append_text, append_info = ("", None) if mode == "baselines" else load_append(setting("APPEND_FILE"))
    except ValueError as exc:
        print(f"configuration error: {exc}")
        return 3
    if append_info:
        (out / "append.txt").write_text(append_text, encoding="utf-8")
        print(f"extra instructions: {append_info['file']}  {append_info['chars']} chars  "
              f"sha256 {append_info['sha256'][:12]}  (added to the system prompt, copy in {out}/append.txt)",
              flush=True)
    elif mode != "baselines":
        print("extra instructions: none", flush=True)

    try:
        wait_for_sandbox(url)
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    env = Env(url)
    task_ids = [task_id] if mode == "full" else list(TASKS)
    gate_started = time.monotonic()
    passed, rows = run_gate(env, task_ids, seed, out / "gate.jsonl")
    gate_seconds = round(time.monotonic() - gate_started, 2)
    print(f"checks took {gate_seconds}s", flush=True)
    if mode == "full" and gate_seconds > GATE_BUDGET_SECONDS:
        print(f"WARNING: checks exceeded the {GATE_BUDGET_SECONDS}s budget for the live run", flush=True)
    (out / "gate.json").write_text(json.dumps(
        {"seed": seed, "passed": passed, "gate_seconds": gate_seconds, "tasks": rows}, indent=2))

    if mode == "baselines":
        print(f"\nbaseline results: {'all checks passed' if passed else 'SOME CHECKS FAILED'}  ->  {out}/gate.json")
        return 0 if passed else 2
    if not passed:
        summary = {"run_id": run_id, "status": "gate_failed", "mode": mode, "tasks": task_ids, "seed": seed,
                   "model_called": False}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\nA baseline check failed, so the model was not called. See gate.json.")
        return 2

    if mode == "full":
        result = run_model(env, task_id, seed, client, model, append_text, limits, out / "episode.jsonl")
        summary = {"run_id": run_id, "status": "completed", "task": task_id, "seed": seed, "model": model,
                   "model_called": True, "append": append_info, "finished_at": now(), **result}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"logs: {out}", flush=True)
        return 1 if result["termination"] == "crash" else 0

    # mode == "all": every task in turn, each with its own step and time limits
    results = {}
    for tid in task_ids:
        try:
            results[tid] = run_model(env, tid, seed, client, model, append_text, limits,
                                     out / f"episode-{tid}.jsonl")
        except Exception as exc:    # one broken task must not stop the others
            print(f"task {tid} crashed: {type(exc).__name__}: {exc}", flush=True)
            results[tid] = {"termination": "crash", "steps": 0, "reward": {"total": None},
                            "error": f"{type(exc).__name__}: {exc}"}
    totals = [r["reward"].get("total") or 0 for r in results.values()]
    summary = {"run_id": run_id, "status": "completed", "mode": "all", "seed": seed, "model": model,
               "model_called": True, "append": append_info, "finished_at": now(),
               "solved": sum(r["termination"] == "success" for r in results.values()),
               "mean_reward": round(sum(totals) / len(totals), 3), "tasks": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n== All tasks ==", flush=True)
    for tid, r in results.items():
        total = r["reward"].get("total")
        print(f"{tid:<18} {r['termination']:<9} reward {total if total is not None else '-':<6} "
              f"steps {r['steps']}", flush=True)
    print(f"solved {summary['solved']}/{len(results)}   mean reward {summary['mean_reward']}   logs: {out}",
          flush=True)
    return 1 if any(r["termination"] == "crash" for r in results.values()) else 0


def run_model(env, task_id, seed, client, model, append_text, limits, log_path):
    print(f"\n== Model run: {model}  task={task_id}  seed={seed} ==", flush=True)
    log = JsonlLog(log_path)
    try:
        result = run_episode(env, task_id, seed, client, append_text, limits, log)
    finally:
        log.close()
    print(f"\ntermination: {result['termination']}   reward: {result['reward']}   steps: {result['steps']}",
          flush=True)
    return result


if __name__ == "__main__":
    sys.exit(main())
