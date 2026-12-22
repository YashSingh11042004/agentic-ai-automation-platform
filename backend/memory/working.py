"""Bounded conversation buffer for chat-style agent loops.

:class:`WorkingMemory` keeps the most recent turns that fit inside a token
budget. Token counts are estimates (about four characters per token plus a
fixed per-message overhead), which is enough to keep a prompt from growing
without bound without shipping a tokenizer.

The system prompt is pinned: it is never evicted and always counts against the
budget. When the newest turn cannot fit together with the system prompt, the
add is refused and the buffer is left unchanged.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

CONVERSATION_ROLES = ("user", "assistant", "tool")
CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(text: str) -> int:
    """Estimate the tokens one message costs, including its fixed overhead."""
    if not isinstance(text, str):
        raise TypeError("message content must be a string")
    return MESSAGE_OVERHEAD_TOKENS + math.ceil(len(text) / CHARS_PER_TOKEN)


class ContextOverflowError(RuntimeError):
    """A message cannot fit in the budget even after evicting every other turn."""


@dataclass(frozen=True, slots=True)
class Turn:
    """One message in the buffer, with its estimated token cost."""

    role: str
    content: str
    tokens: int


class WorkingMemory:
    """Sliding window over conversation turns bounded by an estimated token count.

    Args:
        max_tokens: Total budget, system prompt included.
        system_prompt: Optional pinned instruction text.
        on_evict: Called with each :class:`Turn` as it is evicted.
    """

    def __init__(
        self,
        max_tokens: int,
        system_prompt: str | None = None,
        *,
        on_evict: Callable[[Turn], Any] | None = None,
    ) -> None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if on_evict is not None and not callable(on_evict):
            raise TypeError("on_evict must be callable")
        self._max_tokens = max_tokens
        self._on_evict = on_evict
        self._system: Turn | None = None
        self._turns: deque[Turn] = deque()
        self._evicted_total = 0
        if system_prompt:
            self.set_system(system_prompt)

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def system_prompt(self) -> str | None:
        return self._system.content if self._system is not None else None

    @property
    def token_count(self) -> int:
        """Estimated tokens currently held, system prompt included."""
        system_tokens = self._system.tokens if self._system is not None else 0
        return system_tokens + sum(turn.tokens for turn in self._turns)

    @property
    def evicted_count(self) -> int:
        """Turns dropped by the budget since creation. :meth:`clear` does not count."""
        return self._evicted_total

    @property
    def turns(self) -> tuple[Turn, ...]:
        """Conversation turns, oldest first. The system prompt is not included."""
        return tuple(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def add(self, role: str, content: str) -> list[Turn]:
        """Append a turn and evict the oldest turns needed to stay within budget.

        Returns the evicted turns, oldest first.

        Raises:
            ValueError: For an unknown role. Use :meth:`set_system` for the system prompt.
            ContextOverflowError: If the message plus the system prompt exceed the budget.
        """
        if role == "system":
            raise ValueError("use set_system() to change the system prompt")
        if role not in CONVERSATION_ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {', '.join(CONVERSATION_ROLES)}")
        if not isinstance(content, str):
            raise TypeError("message content must be a string")
        turn = Turn(role=role, content=content, tokens=estimate_tokens(content))
        system_tokens = self._system.tokens if self._system is not None else 0
        if system_tokens + turn.tokens > self._max_tokens:
            raise ContextOverflowError(
                f"message needs about {turn.tokens + system_tokens} tokens but the budget is "
                f"{self._max_tokens}"
            )
        self._turns.append(turn)
        return self._enforce()

    def set_system(self, text: str | None) -> list[Turn]:
        """Replace or clear the pinned system prompt.

        Oldest turns are evicted if the new prompt makes the buffer too large.
        Raises :class:`ContextOverflowError` if the prompt plus the newest turn
        cannot fit; in that case nothing changes.
        """
        if not text:
            self._system = None
            return self._enforce()
        if not isinstance(text, str):
            raise TypeError("system prompt must be a string")
        candidate = Turn(role="system", content=text, tokens=estimate_tokens(text))
        newest = self._turns[-1].tokens if self._turns else 0
        if candidate.tokens + newest > self._max_tokens:
            raise ContextOverflowError(
                f"system prompt needs about {candidate.tokens} tokens; budget is {self._max_tokens}"
            )
        self._system = candidate
        return self._enforce()

    def messages(self) -> list[dict[str, str]]:
        """Turns in chat format, starting with a user message.

        Leading assistant or tool turns are skipped because the Anthropic
        Messages API requires a conversation to begin with a user turn; that
        happens when the oldest turns were evicted mid-exchange.
        """
        turns = list(self._turns)
        start = 0
        while start < len(turns) and turns[start].role != "user":
            start += 1
        return [{"role": turn.role, "content": turn.content} for turn in turns[start:]]

    def clear(self) -> None:
        """Drop all conversation turns. The system prompt is kept."""
        self._turns.clear()

    def snapshot(self) -> dict[str, Any]:
        """Serializable view of the buffer for logs or API responses."""
        return {
            "max_tokens": self._max_tokens,
            "token_count": self.token_count,
            "system_prompt": self.system_prompt,
            "turn_count": len(self._turns),
            "evicted_count": self._evicted_total,
            "messages": self.messages(),
        }

    def _enforce(self) -> list[Turn]:
        evicted: list[Turn] = []
        total = self.token_count
        while total > self._max_tokens and len(self._turns) > 1:
            oldest = self._turns.popleft()
            total -= oldest.tokens
            evicted.append(oldest)
        if evicted:
            self._evicted_total += len(evicted)
            logger.debug("evicted %d turn(s) to fit %d tokens", len(evicted), self._max_tokens)
            if self._on_evict is not None:
                for turn in evicted:
                    self._on_evict(turn)
        return evicted
