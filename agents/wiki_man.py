from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from agents.state import AgentState

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama
    from tools.mcp_client import SoccerMCPClient
    from tools.soccer_search import SoccerSearchTool

logger = logging.getLogger(__name__)

# Default path for league mappings, can be overridden via LEAGUE_MAPPINGS_PATH env var
_DEFAULT_MAPPINGS_PATH = Path(__file__).parent.parent / "data" / "datasets" / "league_mappings.json"


def _load_league_mappings() -> dict[str, int]:
    mappings_path = os.environ.get("LEAGUE_MAPPINGS_PATH", str(_DEFAULT_MAPPINGS_PATH))
    try:
        with open(mappings_path) as f:
            data = json.load(f)
        # Merge leagues and teams into a single lookup
        combined = {}
        combined.update(data.get("leagues", {}))
        combined.update(data.get("teams", {}))
        logger.info("Loaded %d league mappings from %s", len(combined), mappings_path)
        return combined
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("Could not load league mappings from %s: %s", mappings_path, e)
        return {}


class WikiManAgent:

    _league_mappings: dict[str, int] | None = None

    @classmethod
    def _get_league_mappings(cls) -> dict[str, int]:
        if cls._league_mappings is None:
            cls._league_mappings = _load_league_mappings()
        return cls._league_mappings

    def __init__(
        self,
        soccer_search_tool: "SoccerSearchTool",
        soccer_api_tool: "SoccerMCPClient",
        llm: "ChatOllama",
    ) -> None:
        self.soccer_search_tool = soccer_search_tool
        self.soccer_api_tool = soccer_api_tool
        self.llm = llm

    def research(self, state: AgentState) -> AgentState:
        query = state["original_query"]
        intent = state.get("intent")

        # Hype queries should always try the live API for current data
        if intent == "hype":
            tool_choice = "both"
        else:
            tool_choice = self._decide_tool(query)
        logger.info("Tool decision for '%s': %s", query, tool_choice)

        documents: list[dict] = []
        unknown_league_error: str | None = None

        # For hype queries, verify we can identify a known team/league first
        if intent == "hype" and self._get_league_id(query) is None:
            return self._handle_unknown_team(state, query)

        if tool_choice in ("rag", "both"):
            documents.extend(self._search_rag(query))

        if tool_choice in ("api", "both"):
            api_docs, unknown_league_error = self._search_api(query)
            documents.extend(api_docs)

        state = {**state}
        state["retrieved_documents"] = documents
        state["routing_path"] = [*state.get("routing_path", []), "wiki_man"]
        self._build_response(state, query, documents, unknown_league_error)
        return state

    def _build_response(
        self, state: AgentState, query: str, documents: list[dict], error: str | None,
    ) -> None:
        if error:
            state["wiki_man_response"] = error
            state["has_data_error"] = True
            return

        state["has_data_error"] = False

        if not documents:
            state["wiki_man_response"] = (
                "I couldn't find sufficient data to answer that question. "
                "No relevant results were returned from either historical "
                "records or live data sources."
            )
            return

        state["wiki_man_response"] = self._synthesize(query, documents)
    def _handle_unknown_team(self, state: AgentState, query: str) -> AgentState | None:
        """Return early error state when no known team/league is found in the query."""
        error = (
            "I couldn't identify a known team or league in your query. "
            "Please specify a known league (e.g., Premier League, La Liga, "
            "Bundesliga, Serie A, Ligue 1) or a team from one of these leagues."
        )
        state = {**state}
        state["retrieved_documents"] = []
        state["routing_path"] = [*state.get("routing_path", []), "wiki_man"]
        self._build_response(state, query, [], error)
        return state




    def _search_api(self, query: str) -> tuple[list[dict], str | None]:
        logger.info("Querying Soccer API (MCP) for: %s", query)
        try:
            api_data = self._query_api(query)
            if not api_data:
                return [], None
            if (len(api_data) == 1
                    and api_data[0].get("metadata", {}).get("data_type") == "error"):
                return [], api_data[0]["content"]
            return api_data, None
        except Exception:
            logger.exception("Soccer API tool error for query: %s", query)
            return [], None

    def _search_rag(self, query: str) -> list[dict]:
        logger.info("Querying ChromaDB (RAG) for: %s", query)
        try:
            results = self.soccer_search_tool.search(query)
            return [doc for doc in results if doc.get("metadata")]
        except Exception:
            logger.exception("Soccer search tool error for query: %s", query)
            return []

    def _decide_tool(self, query: str) -> Literal["rag", "api", "both"]:
        prompt = (
            "You are a soccer data routing assistant. Given the user query "
            "below, decide which data source is most appropriate:\n"
            "- 'rag': for historical data, match narratives, club histories, "
            "player career profiles, records, or past statistics.\n"
            "- 'api': for live/current data such as today's scores, current "
            "standings, upcoming fixtures, or recent match results.\n"
            "- 'both': when the query needs a mix of historical and current "
            "data.\n\n"
            f"User query: {query}\n\n"
            "Respond with ONLY one of: rag, api, both. Nothing else."
        )

        response = self.llm.invoke(prompt)
        raw = response.content.strip().lower()

        if "both" in raw:
            return "both"
        if "api" in raw:
            return "api"
        # Default to rag for historical / ambiguous queries
        return "rag"

    def _get_league_id(self, query: str) -> int | None:
        query_lower = query.lower()
        mappings = self._get_league_mappings()
        for keyword, league_id in mappings.items():
            if keyword in query_lower:
                return league_id
        return None

    def _query_api(self, query: str) -> list[dict]:
        prompt = (
            "You are a soccer API routing assistant. Given the user query, "
            "decide which API call to make. Choose exactly one:\n"
            "- 'livescores': for live/today's match scores\n"
            "- 'standings': for league table / standings\n"
            "- 'matches': for fixtures or match schedules\n\n"
            f"User query: {query}\n\n"
            "Respond with ONLY one of: livescores, standings, matches. "
            "Nothing else."
        )

        response = self.llm.invoke(prompt)
        raw = response.content.strip().lower()

        league_id = self._get_league_id(query)

        try:
            if "livescores" in raw:
                # Livescores doesn't need a league_id
                logger.info("Querying Soccer API: livescores")
                data = self.soccer_api_tool.get_livescores()
            elif league_id is None:
                # Can't query standings/matches without knowing the league
                logger.warning("No league mapping found for query: %s", query)
                return [
                    {
                        "content": (
                            f"I don't have league information for the team or league "
                            f"mentioned in your query. Please specify a known league "
                            f"(e.g., Premier League, La Liga, Bundesliga, Serie A, "
                            f"Ligue 1, Ekstraklasa, Eredivisie, Primeira Liga) or a "
                            f"team from one of these leagues."
                        ),
                        "metadata": {"source": "system", "data_type": "error"},
                    }
                ]
            elif "standings" in raw:
                logger.info("Querying Soccer API: standings (league_id=%d)", league_id)
                data = self.soccer_api_tool.get_standings(league_id=league_id)
            else:
                logger.info("Querying Soccer API: matches (league_id=%d)", league_id)
                data = self.soccer_api_tool.get_matches(league_id=league_id)
        except Exception:
            logger.exception("API call failed for query: %s", query)
            return []

        if not data or (isinstance(data, dict) and data.get("error")):
            return []

        # Summarize raw API JSON into human-readable text so downstream
        # agents (Critic, Hype Man) can work with it properly
        summary = self._summarize_api_data(data, query)

        return [
            {
                "content": summary,
                "metadata": {"source": "soccer_data_api", "data_type": "live"},
            }
        ]

    def _summarize_api_data(self, data: object, query: str) -> str:
        filtered = self._prefilter_api_data(data, query)
        raw = str(filtered)
        # Truncate very large responses to avoid overwhelming the LLM
        if len(raw) > 4000:
            raw = raw[:4000] + "... [truncated]"

        prompt = (
            "You are a data formatting assistant. Convert the following raw "
            "soccer API JSON data into a clean, human-readable summary.\n\n"
            "IMPORTANT: The user query below specifies which team or topic "
            "they are asking about. You MUST filter the data to ONLY include "
            "results relevant to that specific team or topic. Do NOT include "
            "matches, standings, or data about other teams unless they are "
            "the opponent of the queried team.\n\n"
            f"User query: {query}\n\n"
            f"Raw API data:\n{raw}\n\n"
            "Filtered and clean summary (only data relevant to the query):"
        )

        response = self.llm.invoke(prompt)
        return response.content.strip()

    def _prefilter_api_data(self, data: object, query: str) -> object:
        query_lower = query.lower()

        # Use team/league names from our mappings for filtering, not generic words
        mappings = self._get_league_mappings()
        team_keywords = [kw for kw in mappings.keys() if kw in query_lower]
        
        # If no known teams found, fall back to longer words from query
        # but exclude common soccer terms that would match everything
        if not team_keywords:
            excluded_words = {
                "match", "matches", "next", "last", "score", "scores", 
                "standing", "standings", "table", "fixture", "fixtures",
                "result", "results", "game", "games", "play", "playing",
                "team", "teams", "league", "season", "today", "tomorrow",
            }
            team_keywords = [
                w for w in query_lower.split() 
                if len(w) > 3 and w not in excluded_words
            ]

        if not team_keywords:
            return data

        def _item_matches(item: object) -> bool:
            item_str = str(item).lower()
            return any(kw in item_str for kw in team_keywords)

        # Handle list of items (e.g. list of matches)
        if isinstance(data, list):
            filtered = [item for item in data if _item_matches(item)]
            return filtered if filtered else data

        # Handle dict with a list value (e.g. {"matches": [...]})
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, list) and len(value) > 3:
                    filtered = [item for item in value if _item_matches(item)]
                    if filtered:
                        return {**data, key: filtered}

        return data


    def _synthesize(self, query: str, documents: list[dict]) -> str:
        context_parts: list[str] = []
        for i, doc in enumerate(documents, 1):
            source = doc.get("metadata", {}).get("source", "unknown")
            data_type = doc.get("metadata", {}).get("data_type", "unknown")
            context_parts.append(
                f"[Source {i} — {source} ({data_type})]\n{doc['content']}"
            )
        context = "\n\n".join(context_parts)

        prompt = (
            "You are a soccer research assistant. Answer the user's question "
            "using the source data provided below. Present the data clearly "
            "and directly — if the data contains standings, show the table; "
            "if it contains scores, show the scores. Do not suggest the user "
            "look elsewhere; the data you have IS the answer. Cite sources "
            "with [Source N]. Do not invent facts beyond what the sources say.\n\n"
            f"Question: {query}\n\n"
            f"Source data:\n{context}\n\n"
            "Answer:"
        )

        response = self.llm.invoke(prompt)
        return response.content.strip()
