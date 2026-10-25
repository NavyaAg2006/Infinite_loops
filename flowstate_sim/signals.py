"""Signal control logic and phase state machine."""
from typing import Dict, Any, Tuple
from .models import (
    Intersection,
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    PHASE_ALL_RED,
    MIN_GREEN,
    MAX_GREEN,
    DEFAULT_DURATION,
)


class SignalManager:
    """Manages signal phase transitions, validation, and auto-cycling."""

    @staticmethod
    def set_signal(intersection: Intersection, target_phase: str) -> Tuple[bool, Dict[str, Any]]:
        """Attempt to switch signal to target_phase.
        
        Returns (ok, result_or_error_dict).
        """
        if target_phase not in (PHASE_EW_GREEN, PHASE_NS_GREEN):
            return False, {
                "code": "INVALID_PHASE",
                "message": f"Phase must be '{PHASE_EW_GREEN}' or '{PHASE_NS_GREEN}', got '{target_phase}'",
            }

        # Idempotent: already in target phase and not switching away
        if intersection.phase == target_phase:
            return True, {"effect": "no_change", "phase": intersection.phase}

        # Idempotent: currently in ALL_RED transitioning to target_phase
        if intersection.phase == PHASE_ALL_RED and intersection.target_phase == target_phase:
            return True, {"effect": "no_change", "phase": intersection.phase}

        # Check min_green constraint if currently in active green
        if intersection.phase in (PHASE_EW_GREEN, PHASE_NS_GREEN):
            if intersection.elapsed < MIN_GREEN:
                return False, {
                    "code": "MIN_GREEN_NOT_ELAPSED",
                    "message": (
                        f"Intersection {intersection.id} has elapsed only {intersection.elapsed} ticks "
                        f"(min_green is {MIN_GREEN})"
                    ),
                }

        # Schedule transition: 1 tick of ALL_RED lost time, then target_phase
        intersection.phase = PHASE_ALL_RED
        intersection.remaining = 1
        intersection.target_phase = target_phase
        return True, {"effect": "scheduled", "pending_phase": target_phase}

    @staticmethod
    def set_green_duration(intersection: Intersection, ticks: int) -> Tuple[bool, Dict[str, Any]]:
        """Set duration for intersection.
        
        ticks in [3, 12]: sets duration for current phase (remaining = max(1, ticks - elapsed))
        and all later phases at that intersection.
        """
        if not isinstance(ticks, int) or ticks < MIN_GREEN or ticks > MAX_GREEN:
            return False, {
                "code": "INVALID_DURATION",
                "message": f"Duration ticks must be an integer in [{MIN_GREEN}, {MAX_GREEN}], got {ticks}",
            }

        intersection.duration = ticks
        if intersection.phase in (PHASE_EW_GREEN, PHASE_NS_GREEN):
            intersection.remaining = max(1, ticks - intersection.elapsed)

        return True, {
            "duration": intersection.duration,
            "remaining": intersection.remaining,
            "elapsed": intersection.elapsed,
        }

    @staticmethod
    def advance_signals(intersections: Dict[str, Intersection]) -> None:
        """Step 5 of tick order: decrement remaining, switch phases at 0."""
        for intersection in intersections.values():
            intersection.remaining -= 1
            if intersection.phase in (PHASE_EW_GREEN, PHASE_NS_GREEN):
                intersection.elapsed += 1

            if intersection.remaining <= 0:
                if intersection.phase == PHASE_ALL_RED:
                    # Switch from ALL_RED to target phase
                    intersection.phase = intersection.target_phase
                    intersection.remaining = intersection.duration
                    intersection.elapsed = 0
                elif intersection.phase == PHASE_EW_GREEN:
                    # Switch from EW_GREEN to ALL_RED (lost time 1 tick)
                    intersection.phase = PHASE_ALL_RED
                    intersection.remaining = 1
                    intersection.target_phase = PHASE_NS_GREEN
                elif intersection.phase == PHASE_NS_GREEN:
                    # Switch from NS_GREEN to ALL_RED (lost time 1 tick)
                    intersection.phase = PHASE_ALL_RED
                    intersection.remaining = 1
                    intersection.target_phase = PHASE_EW_GREEN
