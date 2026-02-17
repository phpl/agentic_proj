from __future__ import annotations

import os
from typing import Callable

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_ollama import ChatOllama

from agents.coach import CoachAgent
from agents.critic import CriticAgent
from agents.graph import build_agent_graph
from agents.hype_man import HypeManAgent
from agents.wiki_man import WikiManAgent
from tools.mcp_client import SoccerMCPClient
from tools.soccer_search import SoccerSearchTool


def init_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


def init_chroma(use_http: bool = True):
    embedding_fn = DefaultEmbeddingFunction()

    if use_http:
        chroma_url = os.getenv("CHROMA_URL", "http://localhost:8000")
        client = chromadb.HttpClient(
            host=chroma_url.split("://")[-1].split(":")[0],
            port=int(chroma_url.rsplit(":", 1)[-1]),
        )
    else:
        client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="soccer_data",
        embedding_function=embedding_fn,
    )

    def embed(texts: list[str]) -> list[list[float]]:
        return embedding_fn(texts)

    return collection, embed


def init_graph(use_http_chroma: bool = True):
    llm = init_llm()
    collection, embed = init_chroma(use_http=use_http_chroma)

    soccer_search_tool = SoccerSearchTool(collection, embed)
    soccer_api_tool = SoccerMCPClient()

    coach = CoachAgent(llm)
    wiki_man = WikiManAgent(soccer_search_tool, soccer_api_tool, llm)
    hype_man = HypeManAgent(llm)
    critic = CriticAgent(llm)

    return build_agent_graph(coach, wiki_man, hype_man, critic)


def make_initial_state(query: str, force_intent: str | None = None) -> dict:
    return {
        "original_query": query,
        "intent": force_intent,
        "is_safe_input": True,
        "retrieved_documents": [],
        "wiki_man_response": None,
        "hype_post": None,
        "critic_feedback": None,
        "revision_count": 0,
        "final_response": None,
        "routing_path": [],
        "metadata": {},
        "has_data_error": False,
    }
