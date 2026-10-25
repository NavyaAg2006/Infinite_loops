"""HTTP facade connecting the harness to the sandbox environment."""
import secrets
from typing import Dict, Any, Optional
import requests

from .verifier import PASS_SCORE

DEFAULT_TOOL_TIMEOUT = 60  # per §2.4: 60 s per tool call


class Env:
    """Client facade for interacting with the sandbox environment over HTTP."""

    def __init__(self, base_url: str = "http://sandbox:8000", tool_timeout: int = DEFAULT_TOOL_TIMEOUT):
        url = base_url.rstrip("/")
        if "localhost" in url:
            url = url.replace("localhost", "127.0.0.1")
        self.base_url = url
        self.tool_timeout = tool_timeout
        self.session = requests.Session()
        self.trace_token: Optional[str] = None
        self.task_id: Optional[str] = None
        self.seed: Optional[int] = None
        self.current_state_hash: Optional[str] = None
        self.horizon: int = 60

    def _post(self, path: str, payload: Dict[str, Any], timeout: Optional[int] = None) -> requests.Response:
        url = f"{self.base_url}{path}"
        return self.session.post(url, json=payload, timeout=timeout or self.tool_timeout)

    def _get(self, path: str, timeout: int = 5) -> requests.Response:
        url = f"{self.base_url}{path}"
        return self.session.get(url, timeout=timeout)

    def reset(self, task_id: str, seed: int) -> Dict[str, Any]:
        """Reset environment to the given task and seed, issuing a fresh trace secret token."""
        self.task_id = task_id
        self.seed = seed
        self.trace_token = secrets.token_hex(16)

        resp = self._post("/reset", {
            "task_id": task_id,
            "seed": seed,
            "trace_token": self.trace_token,
        })
        resp.raise_for_status()
        data = resp.json()
        self.current_state_hash = data.get("state_hash")
        self.horizon = data.get("horizon", 60)
        return data

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke a tool in the sandbox and update state hash if available."""
        resp = self._post("/tool", {"name": name, "args": args})
        resp.raise_for_status()
        res = resp.json()

        # Update cached state hash via /state
        try:
            st = self.get_state()
            if st.get("ok"):
                self.current_state_hash = st.get("state_hash")
        except Exception:
            pass

        return res

    def finish(self, reason: str = "completed") -> Dict[str, Any]:
        """Request the sandbox to settle remaining ticks to horizon."""
        resp = self._post("/finish", {"reason": reason}, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        if "state_hash" in data:
            self.current_state_hash = data["state_hash"]
        return data

    def get_trace(self) -> Dict[str, Any]:
        """Retrieve execution trace from sandbox using the private trace token."""
        if not self.trace_token:
            raise RuntimeError("Cannot get trace: environment has not been reset")
        resp = self._post("/trace", {"trace_token": self.trace_token})
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Failed to fetch trace: {data.get('error')}")
        return data["trace"]

    def get_state(self) -> Dict[str, Any]:
        """Fetch current state snapshot."""
        resp = self._get("/state")
        resp.raise_for_status()
        return resp.json()
