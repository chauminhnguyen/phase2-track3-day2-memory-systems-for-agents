"""
memory_backends.py
==================
Implements 4 memory backends for the Multi-Memory Agent:
  1. Short-term  : ConversationBufferMemory (in-process LangChain)
  2. Long-term   : Redis (key-value persistence for user preferences / facts)
  3. Episodic    : JSON log appended to a local file (experience replay)
  4. Semantic    : ChromaDB with sentence-transformers embeddings (similarity search)

All backends expose a minimal unified interface:
    retrieve(query: str)  -> str | list[str]
    save(key: str, value: str, metadata: dict | None)
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Short-Term Memory  (ConversationBufferMemory)
# ---------------------------------------------------------------------------

class ShortTermMemory:
    """Wraps in-memory message history for in-session recall."""

    def __init__(self, memory_key: str = "chat_history", return_messages: bool = True):
        from langchain_core.messages import HumanMessage, AIMessage, BaseMessage # type: ignore
        self._messages: list[BaseMessage] = []
        self._HumanMessage = HumanMessage
        self._AIMessage = AIMessage
        logger.info("[ShortTermMemory] Initialised.")

    # --- LangChain-native helpers ---
    def add_user_message(self, message: str) -> None:
        self._messages.append(self._HumanMessage(content=message))

    def add_ai_message(self, message: str) -> None:
        self._messages.append(self._AIMessage(content=message))

    def get_messages(self) -> list:
        """Return the raw list of BaseMessage objects."""
        return self._messages

    # --- Unified interface ---
    def retrieve(self, query: str | None = None) -> str:
        """Return the full conversation history as a formatted string."""
        if not self._messages:
            return ""
        lines = []
        for msg in self._messages:
            role = "Human" if isinstance(msg, self._HumanMessage) else "AI"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def save(self, key: str, value: str, metadata: dict | None = None) -> None:
        """
        Interprets key as role ('human'|'ai') and saves the message.
        key = 'human' -> add_user_message
        key = 'ai'    -> add_ai_message
        """
        if key.lower() in ("human", "user"):
            self.add_user_message(value)
        else:
            self.add_ai_message(value)

    def clear(self) -> None:
        self._messages.clear()


# ---------------------------------------------------------------------------
# 2. Long-Term Memory  (Redis)
# ---------------------------------------------------------------------------

class LongTermMemory:
    """
    Redis-backed key-value store for durable user preferences and facts.
    Falls back to an in-memory dict when Redis is unavailable.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        ttl_seconds: int = 60 * 60 * 24 * 30,  # 30 days
    ):
        self._ttl = ttl_seconds
        self._fallback: dict[str, str] = {}
        self._redis = None

        try:
            import redis  # type: ignore

            client = redis.Redis(host=host, port=port, db=db, socket_timeout=2)
            client.ping()
            self._redis = client
            logger.info("[LongTermMemory] Connected to Redis at %s:%s.", host, port)
        except Exception as exc:
            logger.warning(
                "[LongTermMemory] Redis unavailable (%s). Using in-memory fallback.", exc
            )

    def set(self, key: str, value: str) -> None:
        if self._redis:
            self._redis.setex(key, self._ttl, value)
        else:
            self._fallback[key] = value

    def get(self, key: str) -> str | None:
        if self._redis:
            raw = self._redis.get(key)
            return raw.decode() if raw else None
        return self._fallback.get(key)

    def keys_matching(self, pattern: str = "*") -> list[str]:
        if self._redis:
            return [k.decode() for k in self._redis.keys(pattern)]
        return list(self._fallback.keys())

    # --- Unified interface ---
    def retrieve(self, query: str) -> str:
        """
        Best-effort keyword match across all stored keys.
        Returns a formatted string of matching key-value pairs.
        """
        results = []
        all_keys = self.keys_matching("*")
        q_lower = query.lower()
        for k in all_keys:
            if any(word in k.lower() for word in q_lower.split()):
                val = self.get(k)
                if val:
                    results.append(f"{k}: {val}")
        return "\n".join(results) if results else ""

    def save(self, key: str, value: str, metadata: dict | None = None) -> None:
        self.set(key, value)


# ---------------------------------------------------------------------------
# 3. Episodic Memory  (JSON Log)
# ---------------------------------------------------------------------------

class EpisodicMemory:
    """
    Appends conversation episodes to a local JSON-lines file for experience recall.
    Each episode contains timestamp, query, response, and optional metadata.
    """

    def __init__(self, log_path: str = "episodic_log.json"):
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.write_text("[]", encoding="utf-8")
        logger.info("[EpisodicMemory] Log at '%s'.", self._path.resolve())

    def _load(self) -> list[dict]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def _dump(self, data: list[dict]) -> None:
        self._path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def append_episode(self, query: str, response: str, metadata: dict | None = None) -> None:
        episodes = self._load()
        episode: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.utcnow().isoformat(),
            "query": query,
            "response": response,
        }
        if metadata:
            episode["metadata"] = metadata
        episodes.append(episode)
        self._dump(episodes)

    # --- Unified interface ---
    def retrieve(self, query: str, top_k: int = 3) -> str:
        """
        Simple keyword-based retrieval over past episodes.
        Returns a formatted string of the most relevant episodes.
        """
        episodes = self._load()
        q_lower = query.lower()
        scored: list[tuple[float, dict]] = []
        for ep in episodes:
            text = (ep.get("query", "") + " " + ep.get("response", "")).lower()
            score = sum(1 for word in q_lower.split() if word in text)
            if score > 0:
                scored.append((score, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        if not top:
            return ""
        parts = []
        for _, ep in top:
            parts.append(
                f"[{ep.get('timestamp', '')}] Q: {ep.get('query', '')} | A: {ep.get('response', '')}"
            )
        return "\n".join(parts)

    def save(self, key: str, value: str, metadata: dict | None = None) -> None:
        """
        key   = the original user query
        value = the AI response
        """
        self.append_episode(query=key, response=value, metadata=metadata)


# ---------------------------------------------------------------------------
# 4. Semantic Memory  (ChromaDB + sentence-transformers)
# ---------------------------------------------------------------------------

class SemanticMemory:
    """
    ChromaDB collection backed by a local sentence-transformer embedding model.
    Provides add / similarity-search capabilities.
    Falls back gracefully when chromadb is unavailable.
    """

    COLLECTION_NAME = "semantic_memory"
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, persist_directory: str = "./chroma_db"):
        self._available = False
        self._collection = None
        self._ef = None

        try:
            import chromadb  # type: ignore
            from chromadb.utils import embedding_functions  # type: ignore

            self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.MODEL_NAME
            )
            client = chromadb.PersistentClient(path=persist_directory)
            self._collection = client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
            self._available = True
            logger.info(
                "[SemanticMemory] ChromaDB ready at '%s' with %d docs.",
                persist_directory,
                self._collection.count(),
            )
        except Exception as exc:
            logger.warning("[SemanticMemory] ChromaDB unavailable (%s). Using keyword fallback.", exc)
            self._fallback_store: list[dict] = []

    def add(self, text: str, doc_id: str | None = None, metadata: dict | None = None) -> str:
        """Embed and store a text document. Returns the assigned document ID."""
        doc_id = doc_id or str(uuid.uuid4())
        meta = metadata if metadata else {"source": "semantic_memory"}
        if self._available and self._collection is not None:
            self._collection.add(
                documents=[text],
                ids=[doc_id],
                metadatas=[meta],
            )
        else:
            self._fallback_store.append({"id": doc_id, "text": text, "metadata": meta})
        return doc_id

    def search(self, query: str, top_k: int = 3) -> list[str]:
        """Return the top_k most semantically similar stored texts."""
        if self._available and self._collection is not None:
            if self._collection.count() == 0:
                return []
            results = self._collection.query(
                query_texts=[query],
                n_results=min(top_k, self._collection.count()),
            )
            return results.get("documents", [[]])[0]
        # Keyword fallback
        q_lower = query.lower()
        scored = [
            (sum(1 for w in q_lower.split() if w in item["text"].lower()), item["text"])
            for item in self._fallback_store
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [text for _, text in scored[:top_k] if _ > 0]

    # --- Unified interface ---
    def retrieve(self, query: str, top_k: int = 3) -> str:
        results = self.search(query, top_k=top_k)
        return "\n".join(results) if results else ""

    def save(self, key: str, value: str, metadata: dict | None = None) -> None:
        """
        key   = doc_id (or any unique label)
        value = text to embed and store
        """
        self.add(text=value, doc_id=key, metadata=metadata)


# ---------------------------------------------------------------------------
# MemoryStack  —  aggregates all 4 backends
# ---------------------------------------------------------------------------

class MemoryStack:
    """
    Top-level container that owns one instance of each memory backend.
    Provides convenience methods for the agent to interact with all backends.
    """

    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        episodic_log_path: str = "episodic_log.json",
        chroma_persist_dir: str = "./chroma_db",
    ):
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory(host=redis_host, port=redis_port)
        self.episodic = EpisodicMemory(log_path=episodic_log_path)
        self.semantic = SemanticMemory(persist_directory=chroma_persist_dir)
        logger.info("[MemoryStack] All backends initialised.")

    def retrieve_from(self, backend: str, query: str) -> str:
        """Route retrieval to the named backend and return context string."""
        backend = backend.lower()
        if backend == "short_term":
            return self.short_term.retrieve(query)
        elif backend == "long_term":
            return self.long_term.retrieve(query)
        elif backend == "episodic":
            return self.episodic.retrieve(query)
        elif backend == "semantic":
            return self.semantic.retrieve(query)
        else:
            logger.warning("[MemoryStack] Unknown backend '%s'; defaulting to short_term.", backend)
            return self.short_term.retrieve(query)

    def save_interaction(
        self,
        query: str,
        response: str,
        backend: str = "short_term",
        metadata: dict | None = None,
    ) -> None:
        """Persist a query/response pair to the appropriate backend."""
        # Always update short-term
        self.short_term.save("human", query)
        self.short_term.save("ai", response)

        backend = backend.lower()
        if backend == "long_term":
            self.long_term.save(key=query[:50], value=response, metadata=metadata)
        elif backend == "episodic":
            self.episodic.save(key=query, value=response, metadata=metadata)
        elif backend == "semantic":
            self.semantic.save(
                key=str(uuid.uuid4()),
                value=f"Q: {query}\nA: {response}",
                metadata=metadata,
            )
        # short_term already handled above
