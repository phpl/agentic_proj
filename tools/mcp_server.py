import os
import json
import logging

import requests
from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

API_BASE = "https://api.soccerdataapi.com"
HEADERS = {"Accept-Encoding": "gzip", "Content-Type": "application/json"}

mcp = FastMCP("soccer-data")


def _get(endpoint: str, params: dict | None = None) -> dict | list:
    auth_token = os.environ.get("AUTH_KEY") or os.environ.get("SOCCER_DATA_API_KEY")
    if not auth_token:
        raise RuntimeError("AUTH_KEY or SOCCER_DATA_API_KEY env var not set")

    query = {"auth_token": auth_token}
    if params:
        query.update(params)

    resp = requests.get(f"{API_BASE}/{endpoint}/", headers=HEADERS, params=query, timeout=30)
    resp.raise_for_status()
    return resp.json()


@mcp.tool()
def get_livescores() -> str:
    """Get live scores for all matches being played right now."""
    data = _get("livescores")
    return json.dumps(data, indent=2)


@mcp.tool()
def get_standings(league_id: int, season: str | None = None) -> str:
    """Get league standings/table.

    Args:
        league_id: League ID (e.g. 228 for Premier League).
        season: Optional season string (e.g. "2023-2024").
    """
    params = {"league_id": league_id}
    if season:
        params["season"] = season
    data = _get("standing", params)
    return json.dumps(data, indent=2)


@mcp.tool()
def get_matches(league_id: int | None = None, date: str | None = None, season: str | None = None) -> str:
    """Get matches by league and/or date.

    Args:
        league_id: Optional league ID.
        date: Optional date string (e.g. "11/08/2023").
        season: Optional season string.
    """
    params = {}
    if league_id:
        params["league_id"] = league_id
    if date:
        params["date"] = date
    if season:
        params["season"] = season
    data = _get("matches", params)
    return json.dumps(data, indent=2)


@mcp.tool()
def get_match(match_id: int) -> str:
    """Get detailed info for a specific match including events, lineups, odds.

    Args:
        match_id: The match ID.
    """
    data = _get("match", {"match_id": match_id})
    return json.dumps(data, indent=2)


if __name__ == "__main__":
    mcp.run()
