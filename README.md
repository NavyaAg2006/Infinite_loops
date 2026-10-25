# FlowState: Coordinated Traffic Signal Control Benchmark

FlowState is a high-fidelity, deterministic micro-simulation benchmark for evaluating LLM reasoning and agentic decision-making on multi-intersection urban traffic networks. It models asymmetric vehicular demand, corridor progression, bottleneck spillback, emergency vehicle preemption, and starvation traps.

The environment strictly adheres to the hackathon single-command contract: isolated sandbox, zero external LLM-as-judge dependencies, programmatic reward with partial credit, reference solutions (oracle ≥ 0.95), and no-op baselines (≤ 0.05).

**Demo Task:** `light_flow` (accessible to LLMs within 20 steps / ~2 minutes).

---

## 1. System Architecture

FlowState is engineered as a **3-tier decoupled architecture** that separates physical simulation, security sandboxing, and agent intelligence:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        AGENT / MODEL RUNNER                            │
│  - 3-Tick Step Advancement (aligned with MIN_GREEN=3)                  │
│  - 1-Turn Sliding Window Context Pruner (~1,200 tokens)                │
│  - Signal Switchability Advisor (SWITCHABLE vs LOCKED)                 │
│  - Adaptive 429 Rate-Limit Retry with Exponential/Header Backoff       │
│  - End-of-Episode Corridor Flush Mechanism (Remaining <= 15 ticks)     │
└─────────────────────────────────▲──────────────────────────────────────┘
                                  │ JSON Tool Calls / Responses
┌─────────────────────────────────▼──────────────────────────────────────┐
│                   TIER 2: SANDBOX BOUNDARY (REST API)                  │
│  - FastAPI / Starlette HTTP Server (sandbox.server, Port 8000)         │
│  - Isolated Endpoints: /reset, /step, /state, /metrics, /health, /trace│
│  - Strict Payload Validation & Non-Mutating Error Envelopes            │
│  - Network Isolation: Agent cannot access internal simulator memory    │
└─────────────────────────────────▲──────────────────────────────────────┘
                                  │ In-Process Control
┌─────────────────────────────────▼──────────────────────────────────────┐
│                TIER 1: PHYSICAL SIMULATION ENGINE                      │
│  - Discrete-Tick Micro-Simulation (flowstate_sim.sim)                  │
│  - Network Topology: 3 Signalized Intersections (I1, I2, I3)           │
│  - Physical Invariants: MIN_GREEN=3, ALL_RED=1 lost clearance time     │
│  - Capacity Constraints: Bottleneck R23 (cap 4), Arterial R12 (cap 6)  │
│  - Anti-Tamper: Rolling Cryptographic SHA-256 State Hash per Tick      │
└─────────────────────────────────▲──────────────────────────────────────┘
                                  │ Execution Trace
┌─────────────────────────────────▼──────────────────────────────────────┐
│                    ZERO-LLM DETERMINISTIC VERIFIER                     │
│  - Mathematical Multi-Objective Scoring: Delay (D), Queue Area (Q),    │
│    Completion Rate (C), Fairness (F), Emergency Travel Time (E)        │
│  - Calibrated Bounds [x_bad, x_good] from Deterministic No-Op & Oracle │
│  - Anti-Cheat & Safety Multipliers: Critical Events & Invalid Actions  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Quick Start

### Option A: Local Execution (Recommended for Fast Iteration)

```bash
# 1. Install dependencies
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your MODEL, API_KEY, and BASE_URL

# 2. Start the Sandbox Server (runs on http://127.0.0.1:8000)
python -m sandbox.server

# 3. In a second terminal, run the benchmark evaluation
# Run single demo task
python -m harness.run --task light_flow --seed 0

# Or run all 6 benchmark scenarios sequentially
python -m harness.run --all

# 4. Verify test suite and invariants (31/31 tests)
python -m pytest
```

### Option B: Containerized Execution (Docker Compose)

```bash
# Run the benchmark pipeline inside isolated containers
docker compose up --build --abort-on-container-exit --exit-code-from harness

# Run baselines across all 6 tasks (no LLM calls)
MODE=baselines docker compose up --build --abort-on-container-exit --exit-code-from harness

# Test with offline deterministic mock solvers (no API key required)
MODEL=mock/solver docker compose up --build --abort-on-container-exit --exit-code-from harness
```

---

## 3. Key Architectural Decisions & Optimizations

### 1. 3-Tick Step Advancement
* **The Decision:** Align `advance_time(ticks=3)` with the physical invariant `MIN_GREEN = 3`.
* **The Rationale:** In urban traffic networks, changing signals more frequently than 3 ticks is physically illegal (`MIN_GREEN_NOT_ELAPSED`), while advancing 10+ ticks is too coarse to catch transient queue surges. Advancing in 3-tick increments cuts total episode decision cycles from 40 down to **20 steps**, halving wall-clock runtime to **under 2 minutes**.

### 2. Context Pruning & Token Sliding Window
* **The Decision:** Enforce a 1-turn sliding window (`Limits.context_budget_tokens = 3500`, `max_turns = 1`).
* **The Rationale:** Traffic state snapshots contain rich multi-intersection data. Accumulating history bloats prompts to >4,700 tokens, exhausting provider TPM (Tokens Per Minute) limits and causing HTTP 429 rate limits. Pruning history to the active decision turn bounds prompt size to **~1,200 tokens**, preventing provider throttling and reducing inference latency by 74%.

### 3. Signal Switchability Advisor (Zero Invalid Actions)
* **The Decision:** Precompute and format signal switchability status directly in the observation header:
  `SWITCHABLE (elapsed >= 3): I1, I2 | LOCKED (elapsed < 3): I3`
* **The Rationale:** Smaller and open-source models often attempt to switch signals immediately after an automated cycle transition, incurring a -2% score penalty per invalid action. Explicit switchability advisories eliminated invalid actions entirely (**0 invalid actions across all 20 steps, `valid_mult = 1.00`**).

### 4. End-of-Episode Corridor Flush
* **The Decision:** Trigger corridor flush mode when `remaining_ticks <= 15`.
* **The Rationale:** All traffic generation ceases by tick 35–45 in standard scenarios. In historical runs, models often switched signals to cross-streets in the final 6 ticks, trapping vehicles on internal links `R12` and `R23` and penalizing completion score (dropping normalized completion from 1.00 to 0.55). The flush locks `I1, I2, I3` to `EW_GREEN` to ensure 100% of in-flight vehicles exit the network.

### 5. Automated Rate-Limit Backoff
* **The Decision:** Implement intelligent HTTP 429 retry handling in `harness/agents.py` with regex parsing of `retry-after` / token reset intervals.
* **The Rationale:** Free and on-demand model endpoints experience brief burst throttles. Adaptive sleep buffers keep evaluations resilient and prevent premature run crashes.

---

## 4. Network Topology

The urban network consists of three signalized intersections (`I1`, `I2`, `I3`) arranged west-to-east along an arterial corridor intersected by cross streets:

```
[North]            N1 (cap 6)                 N2 (cap 6)                 N3 (cap 6)
                      ↓                          ↓                          ↓
[West] W1 (cap 8) → [ I1 ] ── R12 (cap 6) ──→ [ I2 ] ── R23 (cap 4) ──→ [ I3 ] ── XE3 (HOSPITAL)
                      ↑                          ↓                          ↑
[South]            S1 (cap 6)                 XS2 (Exit)                 S3 (cap 6)
                      ↓                                                     ↓
                   XS1/XN1 (Exits)                                       XS3/XN3 (Exits)
```

- **Arterial Axis (EW):** `W1 → I1`, `R12 (I1→I2)`, `R23 (I2→I3)`, `XE3 (I3→Hospital exit)`. `R23` forms an arterial bottleneck with reduced capacity (cap 4).
- **Cross Streets (NS):** `N1`, `S1` feeding `I1`; `N2` feeding `I2`; `N3`, `S3` feeding `I3`.
- **Vehicle Statuses:** Explicit lifecycle: `backlog` (overflow outside network), `on_road` (traveling), `queued` (waiting at stop line), `completed` (reached destination).

---

## 5. Benchmark Scenarios

| Task ID | Level | Horizon | Target Flow | Key Challenge & Phenomenon |
|---|---|---|---|---|
| `light_flow` *(Demo)* | Easy | 60 ticks | ~40 veh | Mild asymmetric EW/NS demand shifting mid-episode. Baseline calibration demo. |
| `rush_hour` | Medium | 80 ticks | ~130 veh | Heavy arterial surges alternating with cross-street waves. Tests progression capacity. |
| `bottleneck` | Medium | 80 ticks | ~85 veh | `R23` capacity constrained to 3. Unchecked upstream green triggers corridor spillback. |
| `emergency_route` | Medium | 80 ticks | ~75 veh | Priority ambulance spawns at `W1` bound for `XE3`. Demands green-wave preemption. |
| `starvation_trap` | Medium | 80 ticks | ~70 veh | Heavy EW volume vs light NS side streets. Greedy arterial hold starves side streets. |
| `network_recovery` | Hard | 100 ticks | ~100 veh | Incident capacity halving + mid-episode emergency vehicle during peak demand. |

---

## 6. Agent Tools

The sandbox exposes typed tools via an isolated HTTP facade. Arguments and return envelopes follow strict JSON schemas:

| Tool | Parameters | Description |
|---|---|---|
| `set_signal(intersection_id, phase)` | `intersection_id` (`I1`, `I2`, `I3`), `phase` (`EW_GREEN`, `NS_GREEN`) | Requests phase change. Enforces `MIN_GREEN = 3` and 1-tick `ALL_RED` lost time. |
| `advance_time(ticks)` | `ticks` (1–10) | Advances the simulation clock by specified ticks (recommended `3`). Returns compact delta and next state. |
| `set_green_duration(intersection_id, ticks)` | `intersection_id`, `ticks` (3–12) | Sets green cycle duration for current and future green phases at target intersection. |
| `get_traffic_state()` | *none* | Global observation: queue lengths, oldest wait, road occupancy, and active phases. |
| `inspect_intersection(intersection_id)` | `intersection_id` | Detailed inspection of approach queues, vehicle types, elapsed time, and switch status. |
| `inspect_emergency_route()` | *none* | Status of emergency vehicle: presence, location, and travel requirements. |

---

## 7. Mathematical Reward & Verification

The verifier operates strictly from the deterministic simulation trace with zero LLM-as-judge dependency:

### Metric Components ($P_k \in [0, 1]$)
- **Delay ($D$):** Average vehicle delay relative to free-flow travel time.
- **Queue Area ($Q$):** Integrated vehicle-ticks spent waiting in queues.
- **Completion Rate ($C$):** Proportion of spawned vehicles reaching their destination.
- **Fairness ($F$):** 95th-percentile wait time across all network approaches.
- **Emergency Delay ($E$):** Travel time of emergency vehicle to Hospital (active in emergency tasks).

$$\text{Base Reward} = \begin{cases} 0.35 D + 0.20 Q + 0.25 C + 0.20 F & \text{without emergency} \\ 0.25 D + 0.15 Q + 0.15 C + 0.15 F + 0.30 E & \text{with emergency} \end{cases}$$

### Multipliers & Penalties
- **Safety Multiplier:** $\text{safety\_mult} = 1 - \min(0.5, 0.05 \times \text{critical\_events})$ (starvation $\ge 30$ ticks, gridlock $\ge 5$ ticks).
- **Validity Multiplier:** $\text{valid\_mult} = 1 - \min(0.3, 0.02 \times \text{invalid\_actions})$.
$$\text{Total Reward} = \text{Base Reward} \times \text{safety\_mult} \times \text{valid\_mult}$$

---

## 8. Interactive Browser Visualizer

FlowState includes a browser-based visualizer ([`visualizer.html`](visualizer.html)) built with Vanilla HTML5/CSS:
* **Live Inspection:** View active green phases, link occupancies, vehicle queues, and elapsed timers.
* **Trace Replay:** Drag-and-drop any `episode.jsonl` trace to replay actions step-by-step with real-time performance graphs.
* **Zero Dependencies:** Runs locally in any web browser without external web servers or frameworks.

---

## 9. Security & Anti-Cheat Summary

1. **Network Boundary:** Sandbox server strictly isolates physical state. Models interact exclusively through typed HTTP tool calls.
2. **Deterministic Cryptographic Audit:** Every tick transition is hashed via rolling SHA-256 state hashing (`hashing.py`). Replay verification confirms exact state matches.
3. **No-Judge Integrity:** Reward computation is 100% mathematical, closed-form, and verifiable without prompt-injection vulnerabilities.
4. **Limits & Caps:** 40-step cap, 10-minute clock timeout, max 10 tool calls per turn, and 4,000-character output cap.