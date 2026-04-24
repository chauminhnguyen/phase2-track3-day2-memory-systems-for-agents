"""
memory_router.py
================
Routes an incoming user query to the most appropriate memory backend.

Routing logic:
  "user_preference"  -> long_term   (Redis)
  "factual_recall"   -> semantic    (ChromaDB)
  "experience_recall"-> episodic    (JSON log)
  "conversation"     -> short_term  (ConversationBufferMemory)  [default]

Two routing strategies are supported:
  1. LLM-based   : Uses a lightweight prompt with the provided LLM client.
  2. Rule-based  : Falls back to keyword/heuristic matching (no LLM required).
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Intent → backend mapping
# ---------------------------------------------------------------------------

INTENT_TO_BACKEND: dict[str, str] = {
    "user_preference": "long_term",
    "factual_recall": "semantic",
    "experience_recall": "episodic",
    "conversation": "short_term",
}

# ---------------------------------------------------------------------------
# Rule-based router (fast, no LLM needed)
# ---------------------------------------------------------------------------

# Keywords that signal each intent category
_PREFERENCE_KEYWORDS = [
    "prefer", "like", "favourite", "favorite", "love", "hate", "dislike",
    "always", "usually", "my style", "my choice", "i want", "i don't want",
    "my preference", "remind me", "remember that i",
]

_FACTUAL_KEYWORDS = [
    "what is", "who is", "when did", "where is", "how does", "explain",
    "define", "tell me about", "fact", "information", "knowledge",
    "describe", "summarize", "what are", "how many", "which",
]

_EXPERIENCE_KEYWORDS = [
    "last time", "previously", "before", "earlier", "we talked", "we discussed",
    "you said", "you told me", "remember when", "last session", "past",
    "history", "ago", "yesterday", "experience", "happened",
]


def _rule_based_classify(query: str) -> str:
    """
    Returns one of: 'user_preference', 'factual_recall', 'experience_recall', 'conversation'.
    Uses keyword matching with a simple priority order.
    """
    q_lower = query.lower()

    # Check each category by keyword overlap score
    scores: dict[str, int] = {
        "user_preference": 0,
        "factual_recall": 0,
        "experience_recall": 0,
    }

    for kw in _PREFERENCE_KEYWORDS:
        if kw in q_lower:
            scores["user_preference"] += 1

    for kw in _FACTUAL_KEYWORDS:
        if kw in q_lower:
            scores["factual_recall"] += 1

    for kw in _EXPERIENCE_KEYWORDS:
        if kw in q_lower:
            scores["experience_recall"] += 1

    best_intent = max(scores, key=lambda k: scores[k])
    if scores[best_intent] == 0:
        return "conversation"
    return best_intent


# ---------------------------------------------------------------------------
# LLM-based router
# ---------------------------------------------------------------------------

_ROUTER_SYSTEM_PROMPT = """You are a memory routing classifier for an AI assistant.
Given a user query, classify it into EXACTLY one of these intents:
  - user_preference  : The user is expressing a personal preference, habit, or setting.
  - factual_recall   : The user wants factual/encyclopaedic information or knowledge.
  - experience_recall: The user is referencing a past conversation or shared experience.
  - conversation     : General chitchat or a question not fitting the above categories.

Reply with ONLY the intent label, nothing else."""

_ROUTER_FEW_SHOT = [
    ("I prefer dark mode in all my apps.", "user_preference"),
    ("What is the capital of France?", "factual_recall"),
    ("Do you remember what we discussed last time about Python?", "experience_recall"),
    ("How are you doing today?", "conversation"),
    ("Remind me that I hate spicy food.", "user_preference"),
    ("Explain transformer architecture to me.", "factual_recall"),
    ("Earlier you mentioned a good book recommendation.", "experience_recall"),
]


def _llm_classify(query: str, llm_client) -> str:
    """
    Uses the provided llm_client (LangChain BaseChatModel) to classify intent.
    Falls back to rule-based if the LLM fails.
    """
    try:
        from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

        few_shot_text = "\n".join(
            f'User: "{q}" -> {intent}' for q, intent in _ROUTER_FEW_SHOT
        )
        prompt = (
            f"{_ROUTER_SYSTEM_PROMPT}\n\nExamples:\n{few_shot_text}\n\n"
            f'Now classify: "{query}"'
        )
        response = llm_client.invoke([SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
                                      HumanMessage(content=f"Examples:\n{few_shot_text}\n\nNow classify: \"{query}\"")])
        label = response.content.strip().lower()

        # Normalise common variations
        label = re.sub(r"[^a-z_]", "", label)
        if label in INTENT_TO_BACKEND:
            logger.info("[MemoryRouter] LLM classified '%s' -> %s", query[:40], label)
            return label
        # Partial match fallback
        for intent in INTENT_TO_BACKEND:
            if intent in label:
                return intent
        return "conversation"
    except Exception as exc:
        logger.warning("[MemoryRouter] LLM routing failed (%s); falling back to rule-based.", exc)
        return _rule_based_classify(query)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_intent(query: str, llm_client=None) -> str:
    """
    Classify the query intent.
    Uses LLM if llm_client is provided, otherwise falls back to rule-based.

    Returns one of: 'user_preference', 'factual_recall', 'experience_recall', 'conversation'
    """
    if llm_client is not None:
        return _llm_classify(query, llm_client)
    return _rule_based_classify(query)


def route_memory(query: str, llm_client=None) -> str:
    """
    Classify query intent and return the name of the memory backend to use.

    Returns one of: 'long_term', 'semantic', 'episodic', 'short_term'
    """
    intent = classify_intent(query, llm_client)
    backend = INTENT_TO_BACKEND.get(intent, "short_term")
    logger.info("[MemoryRouter] '%s' -> intent=%s -> backend=%s", query[:40], intent, backend)
    return backend


def route_memory_with_intent(query: str, llm_client=None) -> tuple[str, str]:
    """
    Returns (intent, backend_name) tuple for full observability.
    """
    intent = classify_intent(query, llm_client)
    backend = INTENT_TO_BACKEND.get(intent, "short_term")
    return intent, backend
