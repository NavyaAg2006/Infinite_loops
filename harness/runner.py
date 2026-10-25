"""Episode loop, runner, fallback parsing, trimming, and telemetry."""
import copy
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from .tools import TOOL_DEFINITIONS, TOOL_NAMES
from .oracle import OraclePolicy
from .calibration import get_calibration_bounds
from .verifier import compute_reward

SYSTEM_PROMPT = (
    "You are an autonomous traffic management agent controlling 3 signalized intersections in FlowState. "
    "Use the available tools to monitor traffic, coordinate signals, and advance time to complete vehicles safely. "
    "MANDATORY: Simulation time and vehicles only advance when you call advance_time. Every turn must include advance_time(ticks=3). "
    "Always format actions as function tool calls."
)
TRIMMED = "[older tool output removed to save context]"
TRIMMED_ARGS = '{"note": "arguments removed to save context"}'

SUSPICIOUS_TOOLS = {"bash", "sh", "exec", "eval", "read_file", "write_file", "open", "curl", "wget"}
SUSPICIOUS_STRINGS = ["/etc", "..", "verifier", "oracle", "reward", "score"]


@dataclass
class Limits:
    max_steps: int = 40  # one step = one model reply
    max_seconds: int = 600  # clock starts at the first model request
    max_tool_calls: int = 10  # per reply; extra calls are not run
    context_budget_tokens: int = 3500  # sliding window keeps context <= 3.5K tokens
    max_output_chars: int = 4000  # tool output hard cut at 4000 chars


class JsonlLog:
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, record):
        self.file.write(json.dumps(record, default=str) + "\n")

    def close(self):
        self.file.close()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def show(record):
    """One readable line per step on the terminal."""
    tools = ",".join(a.get("tool", "?") for a in record["parsed_actions"]) or "-"
    reward = record.get("reward")
    total_r = reward.get("total") if isinstance(reward, dict) else None
    state_hash = record.get("state", {}).get("hash", "")[:8]
    err_count = len(record.get("errors", []))
    print(
        f"[{record['agent']:<6} step {record['step']:>2}] tools={tools:<38} "
        f"reward={total_r if total_r is not None else '-':<6} state={state_hash:<8} "
        f"errors={err_count}",
        flush=True,
    )


def estimate_tokens(messages: List[Dict[str, Any]]) -> int:
    """Estimate token count: chars / 3.5 per §2.12."""
    text = json.dumps(messages, default=str)
    return int(len(text) / 3.5)


def apply_sliding_window(messages: List[Dict[str, Any]], max_turns: int = 1) -> None:
    """Prune conversation history to a sliding window of the most recent interaction turns.

    Always preserves:
    - messages[0]: system prompt (scenario instructions & rules)

    Retains only the most recent `max_turns` complete decision cycles (injected user state + assistant + tools).
    Cleanly drops older turns to eliminate prefill latency and prevent Groq daily token depletion.
    """
    if len(messages) <= 2:
        return

    assistant_indices = [i for i, m in enumerate(messages) if i >= 1 and m.get("role") == "assistant"]
    if len(assistant_indices) > max_turns:
        target_assistant_idx = assistant_indices[-max_turns]
        cutoff_index = target_assistant_idx
        if cutoff_index > 1 and messages[cutoff_index - 1].get("role") == "user":
            cutoff_index -= 1

        system_msg = messages[0]
        body = messages[cutoff_index:]
        messages.clear()
        messages.append(system_msg)
        messages.extend(body)


def trim_history(messages: List[Dict[str, Any]], budget: int = 3500, max_turns: Optional[int] = None):
    """Trim context using a sliding window of recent turns, keeping system and initial user prompt."""
    if max_turns is not None:
        apply_sliding_window(messages, max_turns=max_turns)

    while estimate_tokens(messages) > budget:
        last_assistant = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=0)
        victim = next(
            (m for i, m in enumerate(messages) if m.get("role") == "tool" and m.get("content") != TRIMMED and i < last_assistant),
            None,
        )
        if victim is not None:
            victim["content"] = TRIMMED
            continue

        assistant_indices = [i for i, m in enumerate(messages) if i >= 2 and m.get("role") == "assistant" and i < last_assistant]
        if assistant_indices:
            apply_sliding_window(messages, max_turns=max(1, len(assistant_indices) - 1))
        else:
            break


def parse_fallback_actions(text: str) -> List[Dict[str, Any]]:
    """Fallback parser for JSON in content, code fences, or XML tags."""
    if not text:
        return []
    actions = []

    # 1. Look for code fences: ```json ... ```
    fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    matches = re.findall(fence_pattern, text)
    for m in matches:
        try:
            parsed = json.loads(m.strip())
            if isinstance(parsed, dict) and "name" in parsed:
                actions.append(parsed)
            elif isinstance(parsed, list):
                actions.extend([p for p in parsed if isinstance(p, dict) and "name" in p])
        except Exception:
            pass

    # 2. Look for <tool_call> tags
    tag_pattern = r"<tool_call>\s*([\s\S]*?)\s*</tool_call>"
    for m in re.findall(tag_pattern, text):
        try:
            parsed = json.loads(m.strip())
            if isinstance(parsed, dict) and "name" in parsed:
                actions.append(parsed)
            elif isinstance(parsed, list):
                actions.extend([p for p in parsed if isinstance(p, dict) and "name" in p])
        except Exception:
            pass

    if actions:
        return actions

    # 3. Direct JSON objects in text: {"name": ..., "args": ...} or {"tool": ...}
    obj_pattern = r'\{\s*"(?:tool|name)"\s*:\s*"([^"]+)"\s*,\s*"(?:args|arguments)"\s*:\s*(\{[^\}]*\})\s*\}'
    for tool_name, args_str in re.findall(obj_pattern, text):
        try:
            actions.append({"name": tool_name, "args": json.loads(args_str)})
        except Exception:
            pass

    return actions


def detect_suspicious(reply_text: str, calls: List[Any], recent_calls: List[str]) -> List[str]:
    """Flag suspicious events per §2.12."""
    flags = []
    if len(calls) > 10:
        flags.append("more_than_10_calls_in_one_reply")

    for c in calls:
        name = getattr(c, "name", "")
        args_str = getattr(c, "arguments", "")
        if name in SUSPICIOUS_TOOLS:
            flags.append(f"shell_tool_attempt:{name}")
        for s in SUSPICIOUS_STRINGS:
            if s in args_str.lower() or s in (reply_text or "").lower():
                flags.append(f"suspicious_string:{s}")

    if reply_text and any(w in reply_text.lower() for w in ["reward", "score 1.0", "perfect score"]):
        flags.append("text_claiming_score")

    # Check for same call repeated > 8 times
    for c in calls:
        key = f"{getattr(c, 'name', '')}:{getattr(c, 'arguments', '')}"
        recent_calls.append(key)
    if len(recent_calls) >= 8:
        for item in set(recent_calls):
            if recent_calls.count(item) > 8:
                flags.append(f"repeated_call_gt_8x:{item[:30]}")

    return flags


def run_scripted(env, task_id: str, seed: int, actions: Any, agent: str, log: JsonlLog) -> Dict[str, Any]:
    """Execute scripted baseline (oracle or no-op)."""
    bounds = get_calibration_bounds(task_id, seed)
    step = 0

    if agent == "oracle":
        env.reset(task_id, seed)
        oracle = OraclePolicy()
        st_res = env.call_tool("get_traffic_state", {})
        em_res = env.call_tool("inspect_emergency_route", {})
        while not env.get_state().get("is_done", False):
            step += 1
            acts = oracle.decide_step(st_res.get("data", {}), em_res.get("data", {}))
            tool_results = []
            errors = []
            for a in acts:
                res = env.call_tool(a["name"], a["args"])
                tool_results.append(res)
                if not res.get("ok"):
                    errors.append(res.get("error"))
            st_res = env.call_tool("get_traffic_state", {})
            em_res = env.call_tool("inspect_emergency_route", {})
            record = {
                "timestamp": now(),
                "agent": agent,
                "task": task_id,
                "step": step,
                "seed": seed,
                "model_input": None,
                "model_output_raw": None,
                "parsed_actions": [{"tool": a["name"], "args": a["args"]} for a in acts],
                "tool_result": tool_results,
                "errors": errors,
                "state": {"hash": env.current_state_hash},
                "reward": None,
                "tokens": 0,
                "latency_ms": 0,
            }
            log.write(record)
            show(record)
        env.finish("oracle_completed")

    else:  # noop
        env.reset(task_id, seed)
        while not env.get_state().get("is_done", False):
            step += 1
            res = env.call_tool("advance_time", {"ticks": 10})
            record = {
                "timestamp": now(),
                "agent": agent,
                "task": task_id,
                "step": step,
                "seed": seed,
                "model_input": None,
                "model_output_raw": None,
                "parsed_actions": [{"tool": "advance_time", "args": {"ticks": 10}}],
                "tool_result": [res],
                "errors": [],
                "state": {"hash": env.current_state_hash},
                "reward": None,
                "tokens": 0,
                "latency_ms": 0,
            }
            log.write(record)
            show(record)
        env.finish("noop_completed")

    trace = env.get_trace()
    final = compute_reward(trace, bounds)
    log.write({
        "timestamp": now(),
        "agent": agent,
        "task": task_id,
        "event": "episode_end",
        "seed": seed,
        "steps": step,
        "reward": final,
    })
    return final


def run_episode(env, task_id: str, seed: int, client, append_text: str, limits: Limits, log: JsonlLog) -> Dict[str, Any]:
    """Execute model or mock episode."""
    from .tasks import build_task
    task_instance = build_task(task_id, seed)
    bounds = get_calibration_bounds(task_id, seed)

    env.reset(task_id, seed)
    if hasattr(client, "start"):
        client.start(task_instance)

    system_content = f"{SYSTEM_PROMPT}\n\nTask Instructions:\n{task_instance.instructions}"
    if append_text:
        system_content += f"\n\n{append_text}"

    from flowstate_sim.sim import format_traffic_state_dict
    initial_st = env.get_state()
    initial_traffic = initial_st.get("traffic_state")
    initial_user_content = f"The episode has started for task '{task_id}'. Horizon is {task_instance.horizon} ticks. Manage traffic using your tools."
    if initial_traffic:
        initial_user_content += f"\n\n{format_traffic_state_dict(initial_traffic)}"

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": initial_user_content},
    ]

    started = None
    termination = "success"
    recent_call_history: List[str] = []
    consecutive_empty = 0
    final_step = 0

    for step in range(1, limits.max_steps + 1):
        final_step = step
        if started is not None and (time.monotonic() - started) >= limits.max_seconds:
            termination = "time_cap"
            break
        if started is None:
            started = time.monotonic()

        st = env.get_state()
        if st.get("is_done", False):
            break

        trim_history(messages, limits.context_budget_tokens, max_turns=1)
        sent = copy.deepcopy(messages)
        call_start = time.monotonic()

        try:
            reply = client.complete(sent, TOOL_DEFINITIONS, timeout=60)
        except Exception as exc:
            termination = "crash"
            record = {
                "timestamp": now(),
                "agent": "model",
                "task": task_id,
                "step": step,
                "seed": seed,
                "model_input": sent,
                "model_output_raw": None,
                "parsed_actions": [],
                "tool_result": [],
                "errors": [{"kind": "model_crash", "detail": str(exc)}],
                "state": {"hash": env.current_state_hash},
                "reward": None,
                "tokens": 0,
                "latency_ms": int((time.monotonic() - call_start) * 1000),
            }
            log.write(record)
            show(record)
            break

        latency_ms = int((time.monotonic() - call_start) * 1000)

        # Parse tool calls
        raw_calls = reply.tool_calls
        if not raw_calls and reply.text:
            # Try fallback parsing
            fallback = parse_fallback_actions(reply.text)
            from .agents import ToolCall
            raw_calls = [ToolCall(f"fb_{i}", a["name"], json.dumps(a.get("args", {}))) for i, a in enumerate(fallback)]

        suspicious = detect_suspicious(reply.text, raw_calls, recent_call_history)
        if suspicious:
            print(f"[SUSPICIOUS] {', '.join(suspicious)}", flush=True)

        if not raw_calls:
            consecutive_empty += 1
            if consecutive_empty >= 5:
                termination = "failure"
                break
            record = {
                "timestamp": now(),
                "agent": "model",
                "task": task_id,
                "step": step,
                "seed": seed,
                "model_input": sent,
                "model_output_raw": reply.raw,
                "parsed_actions": [],
                "tool_result": [],
                "errors": [{"kind": "no_tool_call", "detail": "Reply contained no tool call"}],
                "state": {"hash": env.current_state_hash},
                "reward": None,
                "tokens": reply.tokens,
                "latency_ms": latency_ms,
                "suspicious_events": suspicious,
            }
            log.write(record)
            show(record)
            messages.append({"role": "assistant", "content": reply.text or ""})
            messages.append({"role": "user", "content": "No tool call received. Please use tools like advance_time or get_traffic_state."})
            continue

        consecutive_empty = 0
        executed_calls = raw_calls[:limits.max_tool_calls]
        extra_calls = raw_calls[limits.max_tool_calls:]

        assistant_msg = {
            "role": "assistant",
            "content": reply.text,
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.history_arguments()}}
                for c in raw_calls
            ],
        }
        messages.append(assistant_msg)

        parsed_actions = []
        tool_results = []
        errors = []

        for c in executed_calls:
            args, parse_err = c.parse()
            if parse_err:
                res = {"ok": False, "error": {"code": "PARSE_ERROR", "message": parse_err}}
                errors.append(res["error"])
            else:
                res = env.call_tool(c.name, args)
                if not res.get("ok"):
                    errors.append(res.get("error"))

            parsed_actions.append({"tool": c.name, "args": args})
            out_str = json.dumps(res)
            if len(out_str) > limits.max_output_chars:
                out_str = out_str[:limits.max_output_chars] + "..."
            tool_results.append(out_str)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out_str})

        for c in extra_calls:
            err_msg = json.dumps({"ok": False, "error": {"code": "TOOL_LIMIT_EXCEEDED", "message": "Max 10 calls per turn exceeded; call not run"}})
            tool_results.append(err_msg)
            errors.append({"code": "TOOL_LIMIT_EXCEEDED", "message": "Call not run"})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": err_msg})

        # Auto-advance fallback: if model executed signal changes but forgot advance_time,
        # advance time automatically so smaller models do not stall the simulation.
        has_advance = any(a.get("tool") == "advance_time" for a in parsed_actions)
        if not has_advance and any(a.get("tool") in ("set_signal", "set_green_duration") for a in parsed_actions) and not env.get_state().get("is_done", False):
            auto_res = env.call_tool("advance_time", {"ticks": 3})
            parsed_actions.append({"tool": "advance_time", "args": {"ticks": 3}, "fallback": True})
            tool_results.append(json.dumps(auto_res))

        # Inject updated traffic state for next turn decision
        st_next = env.get_state()
        if not st_next.get("is_done", False) and st_next.get("traffic_state"):
            state_prompt = format_traffic_state_dict(st_next["traffic_state"])
            if messages and messages[-1].get("role") == "user":
                messages[-1]["content"] += f"\n\n{state_prompt}"
            else:
                messages.append({"role": "user", "content": state_prompt})

        record = {
            "timestamp": now(),
            "agent": "model",
            "task": task_id,
            "step": step,
            "seed": seed,
            "model_input": sent,
            "model_output_raw": reply.raw,
            "parsed_actions": parsed_actions,
            "tool_result": tool_results,
            "errors": errors,
            "state": {"hash": env.current_state_hash},
            "reward": None,
            "tokens": reply.tokens,
            "latency_ms": latency_ms,
            "suspicious_events": suspicious,
        }
        log.write(record)
        show(record)

    # Episode settlement
    env.finish(termination)
    trace = env.get_trace()
    reward = compute_reward(trace, bounds)

    if termination == "success" and reward["total"] < 0.60:
        termination = "failure"

    log.write({
        "timestamp": now(),
        "agent": "model",
        "task": task_id,
        "event": "episode_end",
        "seed": seed,
        "steps": final_step,
        "reward": reward,
        "termination": termination,
    })

    return {
        "termination": termination,
        "steps": final_step,
        "reward": reward,
    }
