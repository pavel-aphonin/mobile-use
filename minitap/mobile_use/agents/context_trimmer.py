"""
Context Trimmer: keeps the agents_thoughts list bounded to prevent
unbounded prompt growth during long sessions.

Strategy:
- Keep the last N recent thoughts verbatim (configurable, default 6)
- Older thoughts are compressed into a single summary line
- Summary is regenerated every SUMMARY_INTERVAL steps
- Total prompt size stays approximately constant regardless of session length
"""

import hashlib
from collections import Counter

from minitap.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

# How many recent thoughts to keep verbatim
RECENT_THOUGHTS_WINDOW = 6

# How often to regenerate the summary (in steps)
SUMMARY_INTERVAL = 5


def _generate_summary(thoughts: list[str]) -> str:
    """
    Generate a compact summary of older thoughts without LLM.
    Extracts key facts: completed actions, errors, and navigation state.
    """
    if not thoughts:
        return ""

    completed = []
    errors = []
    navigations = []

    for t in thoughts:
        t_lower = t.lower()
        if "successful" in t_lower or "completed" in t_lower or "success" in t_lower:
            # Extract the action description
            completed.append(t.split("]")[-1].strip()[:80] if "]" in t else t[:80])
        elif "failed" in t_lower or "error" in t_lower:
            errors.append(t.split("]")[-1].strip()[:80] if "]" in t else t[:80])
        elif "subgoal" in t_lower or "starting" in t_lower or "next" in t_lower:
            navigations.append(t.split("]")[-1].strip()[:80] if "]" in t else t[:80])

    parts = []
    if completed:
        # Deduplicate and keep last few
        unique_completed = list(dict.fromkeys(completed))[-3:]
        parts.append("Done: " + "; ".join(unique_completed))
    if errors:
        unique_errors = list(dict.fromkeys(errors))[-2:]
        parts.append("Errors: " + "; ".join(unique_errors))
    if navigations:
        unique_navs = list(dict.fromkeys(navigations))[-2:]
        parts.append("Nav: " + "; ".join(unique_navs))

    if not parts:
        # Fallback: just count steps
        parts.append(f"Completed {len(thoughts)} prior steps")

    return "[HISTORY SUMMARY] " + " | ".join(parts)


def trim_thoughts(
    thoughts: list[str],
    recent_window: int = RECENT_THOUGHTS_WINDOW,
) -> list[str]:
    """
    Trim the agents_thoughts list to keep it bounded.

    Returns a new list with:
    - A summary of older thoughts (if any exist beyond the window)
    - The last `recent_window` thoughts verbatim
    """
    if len(thoughts) <= recent_window:
        return thoughts

    old_thoughts = thoughts[:-recent_window]
    recent = thoughts[-recent_window:]

    # Check if first item is already a summary from previous trim
    if old_thoughts and old_thoughts[0].startswith("[HISTORY SUMMARY]"):
        # Include the existing summary context when generating new one
        summary = _generate_summary(old_thoughts[1:])  # Skip old summary
    else:
        summary = _generate_summary(old_thoughts)

    if summary:
        return [summary] + recent
    return recent


class LoopDetector:
    """
    Detects when the agent is stuck in a loop by tracking
    repeated (screen_signature, action) pairs.

    A screen signature is derived from the UI hierarchy elements.
    """

    def __init__(self, max_repeats: int = 3, history_size: int = 10):
        self.max_repeats = max_repeats
        self.history_size = history_size
        self._history: list[str] = []
        self._subtask_attempts: Counter = Counter()
        self._max_subtask_attempts = 5

    def _compute_screen_signature(self, ui_hierarchy: list[dict] | None) -> str:
        """Compute a lightweight hash of the current screen state."""
        if not ui_hierarchy:
            return "empty"

        # Use resource_ids and text content as the signature
        elements = []
        for el in ui_hierarchy[:50]:  # Limit to first 50 elements
            parts = []
            if el.get("resource_id"):
                parts.append(el["resource_id"])
            if el.get("text"):
                parts.append(str(el["text"])[:30])
            if parts:
                elements.append("|".join(parts))

        sig = ":".join(sorted(elements))
        return hashlib.md5(sig.encode()).hexdigest()[:12]

    def _compute_action_signature(self, decisions: str | None) -> str:
        """Compute a lightweight hash of the current action."""
        if not decisions:
            return "none"
        return hashlib.md5(decisions.encode()).hexdigest()[:12]

    def check_and_record(
        self,
        ui_hierarchy: list[dict] | None,
        structured_decisions: str | None,
    ) -> dict | None:
        """
        Record the current step and check for loops.

        Returns None if no loop detected.
        Returns a dict with loop info if a loop is detected:
            {"type": "action_loop", "repeats": N, "message": "..."}
        """
        screen_sig = self._compute_screen_signature(ui_hierarchy)
        action_sig = self._compute_action_signature(structured_decisions)
        step_sig = f"{screen_sig}:{action_sig}"

        self._history.append(step_sig)

        # Keep history bounded
        if len(self._history) > self.history_size:
            self._history = self._history[-self.history_size:]

        # Check for consecutive repeats
        if len(self._history) >= self.max_repeats:
            recent = self._history[-self.max_repeats:]
            if len(set(recent)) == 1:
                return {
                    "type": "action_loop",
                    "repeats": self.max_repeats,
                    "message": (
                        f"Loop detected: same screen+action repeated "
                        f"{self.max_repeats} times consecutively. "
                        f"Signature: {step_sig}"
                    ),
                }

        # Check for ping-pong patterns (A-B-A-B)
        if len(self._history) >= 4:
            last4 = self._history[-4:]
            if last4[0] == last4[2] and last4[1] == last4[3] and last4[0] != last4[1]:
                return {
                    "type": "pingpong_loop",
                    "repeats": 2,
                    "message": (
                        f"Ping-pong loop detected: alternating between two states. "
                        f"States: {last4[0]} <-> {last4[1]}"
                    ),
                }

        return None

    def record_subtask_attempt(self, subtask_id: str) -> bool:
        """
        Record an attempt at a subtask. Returns True if max attempts exceeded.
        """
        self._subtask_attempts[subtask_id] += 1
        return self._subtask_attempts[subtask_id] > self._max_subtask_attempts

    def reset(self):
        """Reset all tracking state."""
        self._history.clear()
        self._subtask_attempts.clear()
