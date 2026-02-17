from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, List

import os

import discord
from discord import app_commands

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

from bootstrap import make_initial_state

logger = logging.getLogger(__name__)

DISCORD_MAX_LENGTH = 2000


class SoccerDiscordBot(discord.Client):

    def __init__(
        self,
        agent_graph: "CompiledStateGraph",
        monitored_channels: list[str],
        hype_channel: str,
        guild_id: str = "",
        **kwargs,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents, **kwargs)

        self.agent_graph = agent_graph
        self.monitored_channels = monitored_channels
        self.hype_channel = hype_channel
        self.guild_id = guild_id

        # Slash command tree
        self.tree = app_commands.CommandTree(self)
        self._register_commands()

    def _register_commands(self) -> None:
        allowed_users_raw = os.getenv("HYPE_ALLOWED_USERS", "")
        allowed_user_ids = {
            uid.strip() for uid in allowed_users_raw.split(",") if uid.strip()
        }

        def is_hype_allowed(interaction: discord.Interaction) -> bool:
            if not allowed_user_ids:
                return True  # no restriction if env var is empty
            return str(interaction.user.id) in allowed_user_ids

        @self.tree.command(
            name="hype",
            description="Generate a high-energy hype post about a team or match",
        )
        @app_commands.describe(query="What do you want hyped? e.g. 'Manchester United next match'")
        @app_commands.check(is_hype_allowed)
        async def hype_command(interaction: discord.Interaction, query: str) -> None:
            await interaction.response.defer(thinking=True)

            initial_state = make_initial_state(query, force_intent="hype")

            try:
                result = await asyncio.to_thread(self.agent_graph.invoke, initial_state)
            except Exception:
                logger.exception("Agent graph failed for /hype query: %s", query)
                await interaction.followup.send(
                    "Sorry, something went wrong generating the hype post."
                )
                return

            hype_post = result.get("hype_post") or result.get("final_response") or ""
            if not hype_post:
                await interaction.followup.send("Couldn't generate a hype post for that query.")
                return

            # Post to hype channel and confirm in the originating channel
            await self.post_hype(hype_post)
            await interaction.followup.send(
                f"Hype post delivered to <#{self.hype_channel}>!"
            )

        @hype_command.error
        async def hype_error(interaction: discord.Interaction, error: app_commands.AppCommandError) -> None:
            if isinstance(error, app_commands.CheckFailure):
                await interaction.response.send_message(
                    "You don't have permission to use /hype.", ephemeral=True
                )
            else:
                logger.exception("Unexpected error in /hype: %s", error)
                await interaction.response.send_message(
                    "Something went wrong.", ephemeral=True
                )

    async def on_ready(self) -> None:
        if self.guild_id:
            guild = discord.Object(id=int(self.guild_id))
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            logger.info("Slash commands synced to guild %s", self.guild_id)
        else:
            await self.tree.sync()
            logger.info("Slash commands synced globally")
        logger.info("SoccerDiscordBot connected as %s", self.user)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return

        if str(message.channel.id) not in self.monitored_channels:
            return

        initial_state = make_initial_state(message.content)

        try:
            result = await asyncio.to_thread(self.agent_graph.invoke, initial_state)
        except Exception:
            logger.exception("Agent graph failed for query: %s", message.content)
            await message.channel.send(
                "Sorry, something went wrong while processing your request."
            )
            return

        final_response = result.get("final_response")
        if final_response:
            await self.post_response(str(message.channel.id), final_response)
        else:
            logger.warning("No response for query: %s", message.content)

    async def post_response(self, channel_id: str, response: str) -> None:
        channel = self.get_channel(int(channel_id))
        if channel is None:
            logger.error("Channel %s not found.", channel_id)
            return
        for chunk in self._split_message(response):
            await channel.send(chunk)

    async def post_hype(self, hype_post: str) -> None:
        channel = self.get_channel(int(self.hype_channel))
        if channel is None:
            logger.error("Hype channel %s not found.", self.hype_channel)
            return
        for chunk in self._split_message(hype_post):
            await channel.send(chunk)

    @staticmethod
    def _split_message(text: str) -> List[str]:
        if len(text) <= DISCORD_MAX_LENGTH:
            return [text]

        chunks: List[str] = []
        remaining = text

        while remaining:
            if len(remaining) <= DISCORD_MAX_LENGTH:
                chunks.append(remaining)
                break

            split_at = remaining.rfind("\n", 0, DISCORD_MAX_LENGTH)

            if split_at == -1 or split_at == 0:
                split_at = DISCORD_MAX_LENGTH
                chunks.append(remaining[:split_at])
                remaining = remaining[split_at:]
            else:
                chunks.append(remaining[: split_at + 1])
                remaining = remaining[split_at + 1 :]

        return chunks

    async def start(self, token: str, **kwargs) -> None:  # type: ignore[override]
        backoff = 1.0
        max_backoff = 60.0

        while True:
            try:
                kwargs.pop("reconnect", None)
                await super().start(token, reconnect=True, **kwargs)
                break
            except (discord.LoginFailure, KeyboardInterrupt):
                raise
            except Exception:
                logger.exception("Connection lost. Retrying in %.1f seconds…", backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)
