from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

from agents.state import AgentState

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)

DISCLAIMER = "\u26a0\ufe0f Please gamble responsibly."


class CriticAgent:

    MAX_REVISIONS = 3

    def __init__(self, llm: "ChatOllama") -> None:
        self.llm = llm

    def review(self, state: AgentState) -> AgentState:
        state = {**state}
        state["routing_path"] = [*state.get("routing_path", []), "critic"]

        intent = state.get("intent")
        source_data = state.get("retrieved_documents") or []

        if intent == "hype":
            revision_count = state.get("revision_count", 0)
            hype_post = state.get("hype_post") or ""

            if revision_count >= self.MAX_REVISIONS:
                logger.warning("Critic: max revisions (%d) reached, using last hype attempt", self.MAX_REVISIONS)
                if DISCLAIMER not in (state.get("hype_post") or ""):
                    state["hype_post"] = f"{state.get('hype_post', '')}\n\n{DISCLAIMER}"
                state["critic_feedback"] = None
                state["final_response"] = state.get("hype_post") or ""
                return state

            issues: List[str] = []

            if not self._check_disclaimer(hype_post):
                issues.append(
                    "The responsible gambling disclaimer is missing. "
                    "Add the following at the end of the post: "
                    f'"{DISCLAIMER}"'
                )

            # Check for placeholder text that should have been replaced
            placeholder_issues = self._check_placeholders(hype_post)
            issues.extend(placeholder_issues)

            inaccuracies = self._check_factual_accuracy(hype_post, source_data)
            issues.extend(inaccuracies)

            state["critic_feedback"] = self._format_feedback(issues, "hype")

            return state

        wiki_response = state.get("wiki_man_response") or ""
        logger.info("Critic: reviewing factual response (%d chars)", len(wiki_response))

        if not source_data or not wiki_response:
            logger.info("Critic: no source data or response to validate, passing through")
            state["critic_feedback"] = None
            return state

        inaccuracies = self._check_factual_accuracy(wiki_response, source_data)
        state["critic_feedback"] = self._format_feedback(inaccuracies, "factual")

        return state

    def _check_factual_accuracy(
        self, response_text: str, source_data: List[dict]
    ) -> List[str]:
        if not source_data:
            return []

        context = self._build_context(source_data)

        prompt = (
            "You are a fact-checker for a soccer chatbot. Compare the RESPONSE "
            "to the SOURCE DATA below.\n\n"
            "RULES:\n"
            "1. ONLY flag cases where the response states a specific fact "
            "(team name, score, date, player) that DIRECTLY CONTRADICTS "
            "the source data.\n"
            "2. Do NOT flag: missing data, formatting, style, tone, emojis, "
            "structure, JSON issues, technical details, or anything you "
            "cannot verify from the source data.\n"
            "3. If a team name or score in the response does not match the "
            "source data, that IS an inaccuracy.\n"
            "4. If you are unsure, it is NOT an inaccuracy.\n\n"
            f"RESPONSE:\n{response_text}\n\n"
            f"SOURCE DATA:\n{context}\n\n"
            "If there are clear contradictions, write each on its own line "
            "starting with 'INACCURACY: '. Otherwise respond with exactly "
            "one word: ACCURATE"
        )

        response = self.llm.invoke(prompt)
        raw = response.content.strip()

        if "ACCURATE" in raw and "INACCURACY" not in raw:
            return []

        return self._parse_inaccuracies(raw)

    def _check_disclaimer(self, hype_post: str) -> bool:
        return DISCLAIMER in hype_post

    @staticmethod
    def _parse_inaccuracies(raw: str) -> List[str]:
        results: List[str] = []
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("INACCURACY:"):
                text = line[len("INACCURACY:"):].strip()
                if text:
                    results.append(text)
        return results

    @staticmethod
    def _format_feedback(issues: List[str], path: str) -> str | None:
        if not issues:
            logger.info("Critic: %s response approved", path)
            return None
        prefix = "Please fix the following issues:" if path == "hype" else "Potential issues noted:"
        logger.info("Critic: found %d issues in %s response: %s", len(issues), path, "; ".join(issues))
        return prefix + "\n" + "\n".join(f"- {issue}" for issue in issues)

    @staticmethod
    def _build_context(source_data: List[dict], max_chars: int = 3000) -> str:
        parts: List[str] = []
        total_len = 0
        for i, doc in enumerate(source_data, 1):
            content = doc.get("content", "")
            source = doc.get("metadata", {}).get("source", "unknown")
            part = f"[Source {i} — {source}]\n{content}"
            if total_len + len(part) > max_chars:
                break
            parts.append(part)
            total_len += len(part)
        return "\n\n".join(parts)

    def _check_placeholders(self, text: str) -> List[str]:
        import re
        
        # Common placeholder patterns
        placeholder_patterns = [
            r'\[TEAM [AB]\]',
            r'\[team [ab]\]',
            r'\[insert [^\]]+\]',
            r'\[INSERT [^\]]+\]',
            r'\[player name\]',
            r'\[PLAYER NAME\]',
            r'\[score\]',
            r'\[SCORE\]',
            r'\[date\]',
            r'\[DATE\]',
            r'\[venue\]',
            r'\[VENUE\]',
            r'\[odds\]',
            r'\[ODDS\]',
        ]
        
        found_placeholders = []
        for pattern in placeholder_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            found_placeholders.extend(matches)
        
        if found_placeholders:
            unique = list(set(found_placeholders))
            return [
                f"Remove placeholder text and use actual data from the source: {', '.join(unique)}"
            ]
        return []
