"""
agent.py
========
The LangGraph agent combining the memory stack, router, context manager, and LLM.
"""

from typing import TypedDict, Annotated, List, Dict, Any, Optional
import os
import logging
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from memory_backends import MemoryStack
from memory_router import route_memory_with_intent
from context_manager import build_context_manager

logger = logging.getLogger(__name__)

# State definition aligned with the rubric
class MemoryState(TypedDict):
    messages: List[Any]
    current_query: str
    user_profile: dict
    episodes: list[dict]
    semantic_hits: list[str]
    memory_budget: int
    backend_used: str
    intent: str
    response: str
    token_stats: Dict[str, Any]

class MultiMemoryAgent:
    def __init__(self, model_name: str = "gpt-3.5-turbo", max_tokens: int = 4000):
        # Initialize subcomponents
        self.memory_stack = MemoryStack()
        self.context_manager = build_context_manager(max_tokens=max_tokens)
        
        # Create LLMs (using ChatOpenAI by default, relies on OPENAI_API_KEY)
        # Note: If no API key, this will error during invoke.
        try:
            self.llm = ChatOpenAI(model=model_name, temperature=0.7)
            self.router_llm = ChatOpenAI(model=model_name, temperature=0.0)
        except Exception as e:
            logger.warning(f"[Agent] Could not init ChatOpenAI, checking if fallback needed: {e}")
            self.llm = None
            self.router_llm = None
            
        self.system_prompt = "You are a helpful and intelligent AI assistant. Use the provided context to answer the user's query accurately."
        
        # Build graph
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(MemoryState)

        workflow.add_node("route_and_retrieve", self.route_and_retrieve)
        workflow.add_node("manage_context", self.manage_context)
        workflow.add_node("generate", self.generate)
        workflow.add_node("save_memory", self.save_memory)

        # Define edges
        workflow.set_entry_point("route_and_retrieve")
        workflow.add_edge("route_and_retrieve", "manage_context")
        workflow.add_edge("manage_context", "generate")
        workflow.add_edge("generate", "save_memory")
        workflow.add_edge("save_memory", END)

        return workflow.compile()

    def route_and_retrieve(self, state: MemoryState) -> MemoryState:
        query = state.get("current_query", "")
        
        # Route
        intent, backend = route_memory_with_intent(query, llm_client=self.router_llm)
        
        # Initialize default
        user_profile = state.get("user_profile", {})
        episodes = state.get("episodes", [])
        semantic_hits = state.get("semantic_hits", [])
        
        # Retrieve context from chosen backend
        context = self.memory_stack.retrieve_from(backend, query)
        
        if backend == "long_term":
            user_profile["retrieved"] = context
        elif backend == "episodic":
            episodes.append({"query": query, "context": context})
        elif backend == "semantic":
            semantic_hits.append(context)
        
        return {
            **state,
            "intent": intent,
            "backend_used": backend,
            "user_profile": user_profile,
            "episodes": episodes,
            "semantic_hits": semantic_hits
        }

    def manage_context(self, state: MemoryState) -> MemoryState:
        # Clear previous context
        self.context_manager.clear(keep_system=False)
        
        # 1. System Prompt (Priority 1)
        self.context_manager.add_to_context(self.system_prompt, priority_level=1, source="system")
        
        # 2. Retrieved Context (Priority 2)
        prof = state.get("user_profile", {}).get("retrieved", "")
        ep = " ".join([e.get("context", "") for e in state.get("episodes", [])])
        sem = " ".join(state.get("semantic_hits", []))
        
        combined_retrieval = f"Profile: {prof}\nEpisodes: {ep}\nSemantic: {sem}".strip()
        if combined_retrieval:
            self.context_manager.add_to_context(
                combined_retrieval, 
                priority_level=2, 
                source=f"retrieved_{state.get('backend_used', 'unknown')}"
            )
            
        # 3. Recent History (Priority 3) - from short-term memory
        short_term_context = self.memory_stack.retrieve_from("short_term", "")
        if short_term_context:
            self.context_manager.add_to_context(
                short_term_context,
                priority_level=3,
                source="short_term_history"
            )
        
        stats = self.context_manager.get_stats()
        
        return {
            **state,
            "memory_budget": stats.get("total_tokens", 0),
            "token_stats": stats
        }

    def generate(self, state: MemoryState) -> MemoryState:
        query = state.get("current_query", "")
        
        # Get optimized context
        optimized_context = self.context_manager.get_optimized_context()
        
        # Construct prompt
        messages = []
        if optimized_context:
            messages.append(SystemMessage(content=optimized_context))
        messages.append(HumanMessage(content=query))
        
        # Generate
        if self.llm:
            response = self.llm.invoke(messages)
            content = response.content
        else:
            # Fallback mock if no LLM
            content = f"Mock response based on context:\n{optimized_context}\n\nUser Query: {query}"
            
        return {
            **state,
            "response": content
        }

    def save_memory(self, state: MemoryState) -> MemoryState:
        query = state.get("current_query", "")
        response = state.get("response", "")
        backend = state.get("backend_used", "short_term")
        intent = state.get("intent", "conversation")
        
        metadata = {"intent": intent}
        
        # Fact Extraction Logic for Long Term Profile (Conflict Handling)
        if backend == "long_term":
            q_lower = query.lower()
            if "tên" in q_lower:
                name = query.split()[-1].replace(".", "")
                self.memory_stack.long_term.save("tên", name)
            elif "dị ứng" in q_lower:
                import re
                match = re.search(r"dị ứng\s+(.*?)\s+chứ không phải", q_lower)
                if match:
                    self.memory_stack.long_term.save("dị ứng", match.group(1).strip())
                else:
                    parts = q_lower.split("dị ứng")
                    if len(parts) > 1:
                        self.memory_stack.long_term.save("dị ứng", parts[1].strip().replace(".", ""))
            elif "thích" in q_lower:
                parts = q_lower.split("thích")
                if len(parts) > 1:
                    self.memory_stack.long_term.save("thích", parts[1].strip().replace(".", ""))
            elif "ghét" in q_lower:
                parts = q_lower.split("ghét")
                if len(parts) > 1:
                    self.memory_stack.long_term.save("ghét", parts[1].strip().replace(".", ""))
            elif "nghề" in q_lower:
                parts = q_lower.split("là")
                if len(parts) > 1:
                    self.memory_stack.long_term.save("nghề nghiệp", parts[-1].strip().replace(".", ""))
            else:
                # Generic fallback save
                self.memory_stack.long_term.save(f"fact_{len(self.memory_stack.long_term.keys_matching('*'))}", query)
        else:
            self.memory_stack.save_interaction(
                query=query,
                response=response,
                backend=backend,
                metadata=metadata
            )
        
        # Update short term separately if long_term extracted
        if backend == "long_term":
             self.memory_stack.short_term.save("human", query)
             self.memory_stack.short_term.save("ai", response)
        
        # Update state messages
        new_messages = state.get("messages", []) + [
            HumanMessage(content=query),
            AIMessage(content=response)
        ]
        
        return {
            **state,
            "messages": new_messages
        }

    def chat(self, query: str) -> dict:
        initial_state = {
            "messages": [],
            "current_query": query,
            "user_profile": {},
            "episodes": [],
            "semantic_hits": [],
            "memory_budget": 0,
            "backend_used": "",
            "intent": "",
            "response": "",
            "token_stats": {}
        }
        
        result = self.graph.invoke(initial_state)
        
        return {
            "response": result.get("response", ""),
            "intent": result.get("intent", ""),
            "backend_used": result.get("backend_used", ""),
            "token_stats": result.get("token_stats", {})
        }
