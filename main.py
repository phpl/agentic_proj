from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

_langsmith_key = os.getenv("LANGSMITH_API_KEY")
if _langsmith_key:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", _langsmith_key)
    os.environ.setdefault("LANGCHAIN_PROJECT", "soccer-discord-agents")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    if os.getenv("LANGCHAIN_TRACING_V2") == "true":
        logger.info(
            "LangSmith tracing enabled (project=%s)",
            os.getenv("LANGCHAIN_PROJECT", "default"),
        )

    discord_token = os.getenv("DISCORD_BOT_TOKEN")
    if not discord_token:
        logger.error("DISCORD_BOT_TOKEN is not set. Exiting.")
        sys.exit(1)

    monitored_channels = [
        ch.strip()
        for ch in os.getenv("DISCORD_MONITORED_CHANNELS", "").split(",")
        if ch.strip()
    ]
    hype_channel = os.getenv("DISCORD_HYPE_CHANNEL", "")

    from bootstrap import init_graph

    graph = init_graph(use_http_chroma=True)
    logger.info("Agent graph compiled.")

    from bot.discord_bot import SoccerDiscordBot

    bot = SoccerDiscordBot(graph, monitored_channels, hype_channel, guild_id=os.getenv("DISCORD_GUILD_ID", ""))
    logger.info("Starting Discord bot…")
    bot.run(discord_token)


if __name__ == "__main__":
    main()
