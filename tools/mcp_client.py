from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client

logger = logging.getLogger(__name__)

SERVER_SCRIPT = str(Path(__file__).parent / "mcp_server.py")


class SoccerMCPClient:

    def __init__(self) -> None:
        self._server_params = StdioServerParameters(
            command=sys.executable,
            args=[SERVER_SCRIPT],
            env={**os.environ},
        )

    async def _call_tool(self, name: str, arguments: dict) -> dict | list:
        async with stdio_client(self._server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)

                if result.isError:
                    logger.error("MCP tool %s returned error: %s", name, result.content)
                    return {}

                for content in result.content:
                    if isinstance(content, types.TextContent):
                        text = content.text.strip()
                        if not text:
                            logger.warning("MCP tool %s returned empty text", name)
                            return {}
                        try:
                            return json.loads(text)
                        except json.JSONDecodeError:
                            logger.warning("MCP tool %s returned non-JSON: %s", name, text[:200])
                            return {"raw_text": text}
        return {}

    def _run(self, name: str, arguments: dict) -> dict | list:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, self._call_tool(name, arguments)).result()
        return asyncio.run(self._call_tool(name, arguments))

    def get_livescores(self) -> dict | list:
        return self._run("get_livescores", {})

    def get_standings(self, league_id: int, season: str | None = None) -> dict | list:
        args: dict = {"league_id": league_id}
        if season:
            args["season"] = season
        return self._run("get_standings", args)

    def get_matches(self, league_id: int | None = None, date: str | None = None, season: str | None = None) -> dict | list:
        args: dict = {}
        if league_id:
            args["league_id"] = league_id
        if date:
            args["date"] = date
        if season:
            args["season"] = season
        return self._run("get_matches", args)
