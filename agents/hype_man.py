from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from agents.state import AgentState

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)


class HypeManAgent:

    DISCLAIMER = "⚠️ Please gamble responsibly."

    def __init__(self, llm: "ChatOllama") -> None:
        self.llm = llm

    def generate_hype(self, state: AgentState) -> AgentState:
        wiki_data = state.get("wiki_man_response") or ""
        feedback = state.get("critic_feedback")
        current_post = state.get("hype_post") or ""

        if feedback and current_post:
            return self._revise_hype(state, wiki_data, current_post, feedback)

        logger.info("Hype Man: generating hype post from %d chars of wiki data", len(wiki_data))

        prompt = (
            "You are the Hype Man, a high-energy soccer content creator for "
            "Discord. Transform the following factual soccer data into an "
            "exciting hype post. Rules:\n"
            "- Use plenty of emojis (🔥⚽🏆💰🎯)\n"
            "- Use betting lingo only if odds are provided in the data — "
            "otherwise skip odds entirely and focus on match excitement\n"
            "- Add calls to action (drop your predictions, who's riding with "
            "us, smash that like, etc.)\n"
            "- ONLY use facts that appear in the data below — do NOT invent "
            "any stats, scores, streaks, records, or player names that are "
            "not in the data\n"
            "- NEVER use placeholders like [TEAM A], [TEAM B], [insert X], "
            "[player name], or any text in square brackets — use ONLY the "
            "actual team names and data provided. If specific data is missing, "
            "omit that part entirely rather than using a placeholder.\n"
            "- If the data mentions team A vs team B, keep that exact order\n"
            "- Keep it under 1500 characters\n"
            "- Do NOT include any gambling disclaimer — it will be added "
            "separately\n\n"
            f"Factual data:\n{wiki_data}\n\n"
            "Hype post:"
        )

        hype_text = self.llm.invoke(prompt).content.strip()
        hype_post = self._append_disclaimer(hype_text)
        logger.info("Hype Man: generated hype post (%d chars)", len(hype_post))

        state = {**state}
        state["hype_post"] = hype_post
        state["routing_path"] = [*state.get("routing_path", []), "hype_man"]
        return state
    def _revise_hype(self, state: AgentState, wiki_data: str, current_post: str, feedback: str) -> AgentState:
        revision_num = state.get("revision_count", 0) + 1
        logger.info("Hype Man: revising hype post (revision #%d), feedback: %s", revision_num, feedback)

        prompt = (
            "You are the Hype Man revising your soccer hype post based on "
            "reviewer feedback. Fix ONLY the specific issues listed below. "
            "Do not change anything else. Keep the post exciting with "
            "emojis and calls to action.\n"
            "CRITICAL: Only use facts from the original data below. "
            "Do NOT invent any stats, scores, or facts.\n"
            "- NEVER use placeholders like [insert X] — if data is missing, "
            "simply omit that information\n"
            "- Do NOT include any gambling disclaimer — it will be added "
            "separately\n\n"
            f"Original data:\n{wiki_data}\n\n"
            f"Current post:\n{current_post}\n\n"
            f"Reviewer feedback:\n{feedback}\n\n"
            "Revised hype post:"
        )

        hype_text = self.llm.invoke(prompt).content.strip()
        hype_post = self._append_disclaimer(hype_text)
        logger.info("Hype Man: revised hype post (%d chars)", len(hype_post))

        state = {**state}
        state["hype_post"] = hype_post
        state["revision_count"] = revision_num
        state["routing_path"] = [*state.get("routing_path", []), "hype_man"]
        return state

    def _append_disclaimer(self, hype_text: str) -> str:
        if self.DISCLAIMER not in hype_text:
            return f"{hype_text}\n\n{self.DISCLAIMER}"
        return hype_text

