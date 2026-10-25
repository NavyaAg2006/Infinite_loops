"""Tool schemas and definitions for FlowState agent function calling."""
from typing import List, Dict, Any

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_intersection",
            "description": "Inspect detailed state of a specific intersection: active phase, ticks remaining, elapsed green, and incoming road queues.",
            "parameters": {
                "type": "object",
                "properties": {
                    "intersection_id": {
                        "type": "string",
                        "enum": ["I1", "I2", "I3"],
                        "description": "ID of intersection to inspect (I1, I2, or I3).",
                    },
                },
                "required": ["intersection_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_signal",
            "description": "Schedule a signal switch to EW_GREEN or NS_GREEN. CRITICAL: Switching signals requires 1 tick of ALL_RED clearance; you MUST call advance_time in the same turn for the switch to take effect and for vehicles to move.",
            "parameters": {
                "type": "object",
                "properties": {
                    "intersection_id": {
                        "type": "string",
                        "enum": ["I1", "I2", "I3"],
                        "description": "ID of intersection.",
                    },
                    "phase": {
                        "type": "string",
                        "enum": ["EW_GREEN", "NS_GREEN"],
                        "description": "Target green phase (EW_GREEN or NS_GREEN).",
                    },
                },
                "required": ["intersection_id", "phase"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_green_duration",
            "description": "Configure default green duration in ticks [3..12] for an intersection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "intersection_id": {
                        "type": "string",
                        "enum": ["I1", "I2", "I3"],
                        "description": "ID of intersection.",
                    },
                    "ticks": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 12,
                        "description": "Duration in ticks between 3 and 12.",
                    },
                },
                "required": ["intersection_id", "ticks"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_emergency_route",
            "description": "Check if an active emergency vehicle is on the network and view its current location and route.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "advance_time",
            "description": "Advance the simulation clock forward by ticks [1..10]. MANDATORY: You must call advance_time(ticks=3) on every turn so vehicles travel, queues clear, and signal changes take effect.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticks": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "Number of ticks to simulate forward [1..10]. Recommended: 3 ticks per step (matches physical MIN_GREEN).",
                    },
                },
                "required": ["ticks"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_DEFINITIONS}
