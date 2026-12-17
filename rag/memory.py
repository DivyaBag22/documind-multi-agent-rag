from collections import deque
from typing import Deque, Tuple


class SlidingWindowMemory:
    """Bounded conversation memory that retains the last `max_turns` user/assistant exchanges."""

    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns
        self._turns: Deque[Tuple[str, str]] = deque(maxlen=max_turns)

    def add_exchange(self, user_message: str, assistant_message: str) -> None:
        self._turns.append((user_message.strip(), assistant_message.strip()))

    def get_formatted_history(self) -> str:
        if not self._turns:
            return "None"
        lines = []
        for user_msg, ai_msg in self._turns:
            lines.append(f"User: {user_msg}")
            lines.append(f"Assistant: {ai_msg}")
        return "\n".join(lines)

    def clear(self) -> None:
        self._turns.clear()


def get_memory(max_turns: int = 6) -> SlidingWindowMemory:
    return SlidingWindowMemory(max_turns=max_turns)
