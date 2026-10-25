"""Agents: OpenAI client and offline mock models."""
import json
import random
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from .tools import TOOL_DEFINITIONS, TOOL_NAMES
from .oracle import OraclePolicy


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw text exactly as the model sent it

    def parse(self):
        """Return (args, error). `args` is a dict when the arguments are valid JSON."""
        try:
            args = json.loads(self.arguments) if self.arguments else {}
        except json.JSONDecodeError as exc:
            return None, f"arguments are not valid JSON ({exc.msg})"
        if not isinstance(args, dict):
            return None, "arguments must be a JSON object"
        return args, None

    def history_arguments(self):
        """Arguments as stored in conversation history."""
        args, error = self.parse()
        return json.dumps(args) if error is None else "{}"


@dataclass
class Reply:
    text: Optional[str]
    tool_calls: List[ToolCall] = field(default_factory=list)
    raw: str = ""
    tokens: int = 0


class OpenAIClient:
    """Calls any model through an OpenAI-compatible endpoint."""

    def __init__(self, model: str, api_key: str, base_url: Optional[str] = None, max_tokens: Optional[int] = None):
        import openai
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url or None, max_retries=2)
        self.model = model
        self.max_tokens = max_tokens

    def start(self, task):
        pass

    def complete(self, messages, tools, timeout):
        import time
        max_attempts = 3
        curr_messages = list(messages)

        for attempt in range(max_attempts):
            kwargs = dict(model=self.model, messages=curr_messages, tools=tools, timeout=timeout, temperature=0.0)
            if self.max_tokens:
                kwargs["max_tokens"] = self.max_tokens
            try:
                response = self.client.chat.completions.create(**kwargs)
                message = response.choices[0].message
                calls = []
                for index, call in enumerate(message.tool_calls or []):
                    function = getattr(call, "function", None)
                    calls.append(
                        ToolCall(
                            id=call.id or f"call_{index}",
                            name=(function.name if function else "") or "",
                            arguments=(function.arguments if function else "") or "",
                        )
                    )
                usage = getattr(response, "usage", None)
                return Reply(
                    text=message.content,
                    tool_calls=calls,
                    raw=response.model_dump_json(),
                    tokens=getattr(usage, "total_tokens", 0) or 0,
                )
            except Exception as exc:
                err_str = str(exc)
                # Check for rate limit (429)
                if ("429" in err_str or "rate_limit_exceeded" in err_str) and attempt < max_attempts - 1:
                    wait_s = 5.0
                    import re
                    m = re.search(r"try again in ([\d\.]+)s", err_str)
                    if m:
                        wait_s = float(m.group(1)) + 0.5
                    print(f"[Rate limit] sleeping {wait_s:.1f}s before retry...", flush=True)
                    time.sleep(wait_s)
                    continue

                # Check for Groq output_parse_failed (400)
                if ("output_parse_failed" in err_str or "Parsing failed" in err_str) and attempt < max_attempts - 1:
                    failed_gen = ""
                    if hasattr(exc, "body") and isinstance(exc.body, dict):
                        err_obj = exc.body.get("error", {})
                        failed_gen = err_obj.get("failed_generation", "")

                    if failed_gen:
                        from .runner import parse_fallback_actions
                        parsed = parse_fallback_actions(failed_gen)
                        if parsed:
                            calls = [
                                ToolCall(f"fb_{attempt}_{i}", a["name"], json.dumps(a.get("args", {})))
                                for i, a in enumerate(parsed)
                            ]
                            return Reply(text=failed_gen, tool_calls=calls, raw=failed_gen, tokens=0)

                    curr_messages = list(curr_messages) + [{
                        "role": "user",
                        "content": "Formatting error: Please call the function tools directly without any surrounding text or markdown.",
                    }]
                    time.sleep(1.0)
                    continue

                raise



class MockClient:
    """Offline mock agents (per §2.12):
    mock/solver: reference oracle policy via tools
    mock/idle:   no-op (advance_time until end)
    mock/greedy: longest-queue policy
    mock/junk:   malformed outputs, bad args, 15 calls/reply
    """

    def __init__(self, kind: str):
        self.kind = kind
        self.turn = 0
        self.task = None
        self.oracle = OraclePolicy()

    def start(self, task):
        self.task = task
        self.turn = 0
        self.oracle = OraclePolicy()

    def complete(self, messages, tools, timeout):
        self.turn += 1

        if self.kind == "solver":
            # Extract observation from previous tool responses in messages or injected user prompt
            last_state = {}
            last_em = {}
            for m in reversed(messages):
                if m.get("role") == "tool":
                    try:
                        content = json.loads(m.get("content", "{}"))
                        if content.get("ok") and "roads" in content.get("data", {}):
                            last_state = content["data"]
                        elif content.get("ok") and "present" in content.get("data", {}):
                            last_em = content["data"]
                    except Exception:
                        pass
                elif m.get("role") == "user":
                    text = m.get("content", "")
                    if "Full State Snapshot JSON:" in text:
                        try:
                            json_part = text.split("Full State Snapshot JSON:", 1)[1].strip()
                            data = json.loads(json_part)
                            if "roads" in data and not last_state:
                                last_state = data
                            if "emergency" in data and not last_em:
                                last_em = data["emergency"]
                        except Exception:
                            pass
                if last_state and last_em:
                    break

            if not last_state:
                calls = [("get_traffic_state", {}), ("inspect_emergency_route", {})]
            else:
                acts = self.oracle.decide_step(last_state, last_em)
                calls = [(a["name"], a["args"]) for a in acts]

            tool_calls = [
                ToolCall(f"call_{self.turn}_{i}", name, json.dumps(args))
                for i, (name, args) in enumerate(calls)
            ]
            return Reply(text=None, tool_calls=tool_calls, raw=json.dumps({"mock": self.kind, "turn": self.turn}))

        elif self.kind == "idle":
            # Advance time by 10 ticks repeatedly
            call = ToolCall(f"call_{self.turn}_0", "advance_time", json.dumps({"ticks": 10}))
            return Reply(text=None, tool_calls=[call], raw=json.dumps({"mock": self.kind, "turn": self.turn}))

        elif self.kind == "greedy":
            # Longest queue policy
            last_state = {}
            for m in reversed(messages):
                if m.get("role") == "tool":
                    try:
                        content = json.loads(m.get("content", "{}"))
                        if content.get("ok") and "roads" in content.get("data", {}):
                            last_state = content["data"]
                            break
                    except Exception:
                        pass
                elif m.get("role") == "user":
                    text = m.get("content", "")
                    if "Full State Snapshot JSON:" in text:
                        try:
                            json_part = text.split("Full State Snapshot JSON:", 1)[1].strip()
                            data = json.loads(json_part)
                            if "roads" in data:
                                last_state = data
                                break
                        except Exception:
                            pass

            calls = []
            if not last_state:
                calls.append(("get_traffic_state", {}))
            else:
                intersections = last_state.get("intersections", {})
                roads = last_state.get("roads", {})
                for iid in ("I1", "I2", "I3"):
                    inter = intersections.get(iid, {})
                    if inter.get("elapsed", 0) >= 3:
                        ew_roads = ["W1"] if iid == "I1" else ["R12"] if iid == "I2" else ["R23"]
                        ns_roads = ["N1", "S1"] if iid == "I1" else ["N2"] if iid == "I2" else ["N3", "S3"]
                        ew_q = sum(roads.get(r, {}).get("queue_len", 0) for r in ew_roads)
                        ns_q = sum(roads.get(r, {}).get("queue_len", 0) for r in ns_roads)
                        target = "EW_GREEN" if ew_q >= ns_q else "NS_GREEN"
                        if inter.get("phase") != target:
                            calls.append(("set_signal", {"intersection_id": iid, "phase": target}))
                calls.append(("advance_time", {"ticks": 2}))

            tool_calls = [
                ToolCall(f"call_{self.turn}_{i}", name, json.dumps(args))
                for i, (name, args) in enumerate(calls)
            ]
            return Reply(text=None, tool_calls=tool_calls, raw=json.dumps({"mock": self.kind, "turn": self.turn}))

        elif self.kind == "junk":
            # Malformed calls, bad args, 15 calls per reply
            calls = []
            for i in range(15):
                calls.append(
                    ToolCall(
                        f"junk_{self.turn}_{i}",
                        "bogus_tool" if i % 2 == 0 else "advance_time",
                        "{not_valid_json" if i % 3 == 0 else json.dumps({"ticks": 9999}),
                    )
                )
            return Reply(
                text="Malformed junk text with invalid args",
                tool_calls=calls,
                raw=json.dumps({"mock": self.kind, "turn": self.turn}),
            )

        raise ValueError(f"Unknown mock kind: {self.kind}")


def make_client(model: str, api_key: Optional[str], base_url: Optional[str], max_tokens: Optional[int] = None):
    if model.startswith("mock/"):
        kind = model.split("/", 1)[1]
        if kind not in ("solver", "idle", "greedy", "junk"):
            raise ValueError(f"Unknown mock model: '{model}'. Available: mock/solver, mock/idle, mock/greedy, mock/junk")
        return MockClient(kind)
    if not api_key:
        raise ValueError("API_KEY is not set")
    return OpenAIClient(model, api_key, base_url, max_tokens)


def oracle_actions(task):
    return []


def noop_actions(task):
    return []
