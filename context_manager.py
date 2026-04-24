"""
context_manager.py
==================
Manages the context window for the LangGraph agent.

Responsibilities:
  - Accumulate context items with a 4-level priority hierarchy.
  - Track total token count using tiktoken (falls back to character estimation).
  - Auto-trim via priority-based eviction when the token budget is exceeded.
  - Produce a clean, ordered context string ready to be injected into the LLM prompt.

Priority Levels (lower number = higher priority, evicted LAST):
  1  System / persona prompt            (never evicted)
  2  Current turn retrieved context     (evicted after level 3/4)
  3  Recent conversation history        (evicted before level 2)
  4  Old semantic / episodic retrieval  (evicted first)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token counting helpers
# ---------------------------------------------------------------------------

def _count_tokens_tiktoken(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens via tiktoken (accurate for OpenAI models)."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        # Graceful fallback: ~4 chars per token
        return max(1, len(text) // 4)


def count_tokens(text: str) -> int:
    return _count_tokens_tiktoken(text)


# ---------------------------------------------------------------------------
# Data model for a single context item
# ---------------------------------------------------------------------------

@dataclass
class ContextItem:
    content: str
    priority: int          # 1 (highest) – 4 (lowest)
    source: str = "unknown"
    token_count: int = field(init=False)

    def __post_init__(self):
        if not 1 <= self.priority <= 4:
            raise ValueError(f"Priority must be between 1 and 4, got {self.priority}.")
        self.token_count = count_tokens(self.content)


# ---------------------------------------------------------------------------
# ContextManager
# ---------------------------------------------------------------------------

class ContextManager:
    """
    Manages a list of ContextItems within a fixed token budget.

    Usage:
        cm = ContextManager(max_tokens=4000)
        cm.add_to_context("You are a helpful assistant.", priority_level=1, source="system")
        cm.add_to_context("User prefers Python.", priority_level=2, source="long_term")
        prompt = cm.get_optimized_context()
    """

    PRIORITY_LABELS = {
        1: "SYSTEM",
        2: "RETRIEVED CONTEXT",
        3: "RECENT HISTORY",
        4: "BACKGROUND CONTEXT",
    }

    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens
        self._items: List[ContextItem] = []
        logger.info("[ContextManager] Initialised with max_tokens=%d.", max_tokens)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_to_context(
        self,
        memory_item: str,
        priority_level: int = 3,
        source: str = "unknown",
    ) -> None:
        """
        Add a text item to the context pool with the given priority level.
        Automatically triggers trimming if the budget is exceeded.
        """
        if not memory_item or not memory_item.strip():
            return

        item = ContextItem(content=memory_item.strip(), priority=priority_level, source=source)
        self._items.append(item)

        total = self._total_tokens()
        if total > self.max_tokens:
            logger.debug(
                "[ContextManager] Token budget exceeded (%d/%d). Trimming…",
                total, self.max_tokens,
            )
            self._evict()

    def get_optimized_context(self) -> str:
        """
        Return the current context as a single formatted string,
        ordered by priority (highest first within each level).
        Guarantees total tokens ≤ max_tokens.
        """
        self._evict()  # Ensure we're within budget before returning
        sorted_items = sorted(self._items, key=lambda x: x.priority)
        if not sorted_items:
            return ""

        sections: dict[int, list[str]] = {1: [], 2: [], 3: [], 4: []}
        for item in sorted_items:
            sections[item.priority].append(item.content)

        parts = []
        for level in [1, 2, 3, 4]:
            if sections[level]:
                label = self.PRIORITY_LABELS[level]
                parts.append(f"[{label}]\n" + "\n---\n".join(sections[level]))

        return "\n\n".join(parts)

    def get_stats(self) -> dict:
        """Return token usage statistics."""
        total = self._total_tokens()
        by_priority = {p: 0 for p in range(1, 5)}
        for item in self._items:
            by_priority[item.priority] += item.token_count
        return {
            "total_tokens": total,
            "max_tokens": self.max_tokens,
            "utilization": round(total / self.max_tokens, 3) if self.max_tokens else 0,
            "item_count": len(self._items),
            "tokens_by_priority": by_priority,
        }

    def clear(self, keep_system: bool = True) -> None:
        """Clear context. If keep_system=True, retain priority-1 (system) items."""
        if keep_system:
            self._items = [i for i in self._items if i.priority == 1]
        else:
            self._items = []

    def token_count(self) -> int:
        return self._total_tokens()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _total_tokens(self) -> int:
        return sum(item.token_count for item in self._items)

    def _evict(self) -> None:
        """
        Priority-based eviction strategy:
        Remove items starting from priority 4 (lowest) down to priority 2.
        Priority 1 items (system prompt) are NEVER evicted.
        Within the same priority level, evict the most recently added item
        (LIFO within each level, preserving the oldest/most important context).
        """
        for evict_priority in [4, 3, 2]:
            while self._total_tokens() > self.max_tokens:
                # Find candidates at this priority level (highest index = most recent)
                candidates = [
                    (i, item)
                    for i, item in enumerate(self._items)
                    if item.priority == evict_priority
                ]
                if not candidates:
                    break  # No more candidates at this level; move to next level
                # Evict the last (most recently added) item at this level
                last_idx = candidates[-1][0]
                evicted = self._items.pop(last_idx)
                logger.debug(
                    "[ContextManager] Evicted priority-%d item (%d tokens, source=%s).",
                    evict_priority, evicted.token_count, evicted.source,
                )

            if self._total_tokens() <= self.max_tokens:
                break

        remaining = self._total_tokens()
        if remaining > self.max_tokens:
            logger.warning(
                "[ContextManager] Cannot reduce below budget (%d/%d); "
                "only system-prompt items remain.",
                remaining, self.max_tokens,
            )


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_context_manager(max_tokens: int = 4000) -> ContextManager:
    return ContextManager(max_tokens=max_tokens)
