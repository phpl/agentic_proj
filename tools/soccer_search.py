from __future__ import annotations

import logging
from typing import Any, Callable

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


class SoccerSearchTool:

    def __init__(
        self,
        collection: Any,
        embedding_fn: Callable[[list[str]], list[list[float]]],
        top_k: int = 5,
    ):
        self.collection = collection
        self.embedding_fn = embedding_fn
        self.top_k = top_k

    def search(self, query: str) -> list[dict]:
        query_embedding = self.embedding_fn([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.top_k,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        if not documents:
            return [
                {
                    "content": f"No matches found for query: {query}",
                    "metadata": {},
                }
            ]

        return [
            {"content": doc, "metadata": meta}
            for doc, meta in zip(documents, metadatas)
        ]


_search_tool_instance: SoccerSearchTool | None = None
_search_tool_instance: SoccerSearchTool | None = None


def init_soccer_search_tool(tool_instance: SoccerSearchTool) -> None:
    global _search_tool_instance
    _search_tool_instance = tool_instance


@tool
def soccer_search(query: str) -> list[dict]:
    """Search historical soccer data in the vector store.

    Use this tool to find match narratives, club histories, player profiles,
    and statistical insights from the embedded soccer dataset.

    Args:
        query: Natural language search query about soccer history or stats.

    Returns:
        List of relevant documents with content and metadata.
    """
    if _search_tool_instance is None:
        raise RuntimeError(
            "SoccerSearchTool not initialised. Call init_soccer_search_tool() first."
        )
    return _search_tool_instance.search(query)
