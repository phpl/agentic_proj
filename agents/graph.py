from __future__ import annotations

from typing import TYPE_CHECKING

from agents.state import AgentState

if TYPE_CHECKING:
    from agents.coach import CoachAgent
    from agents.critic import CriticAgent
    from agents.hype_man import HypeManAgent
    from agents.wiki_man import WikiManAgent


def route_after_guard(state: AgentState) -> str:
    if not state.get("is_safe_input", True):
        return "respond"
    # If intent was pre-set (e.g. /hype slash command), skip classification
    if state.get("intent") in ("factual", "hype"):
        return "wiki_man"
    return "coach_classify"


def route_after_classify(state: AgentState) -> str:
    if state.get("intent") == "unclassifiable":
        return "respond"
    return "wiki_man"


def route_after_wiki_man(state: AgentState) -> str:
    if state.get("has_data_error"):
        return "respond"
    if state.get("intent") == "hype":
        return "hype_man"
    return "critic"


def route_after_critic(state: AgentState) -> str:
    if state.get("critic_feedback") is None:
        return "respond"
    if state.get("hype_post") is None:
        return "respond"
    # Factual queries don't loop back — just respond
    if state.get("intent") != "hype":
        return "respond"
    return "hype_man"


def build_agent_graph(
    coach: "CoachAgent",
    wiki_man: "WikiManAgent",
    hype_man: "HypeManAgent",
    critic: "CriticAgent",
):
    from langgraph.graph import END, StateGraph

    graph = StateGraph(AgentState)

    graph.add_node("coach_guard", coach.check_prompt_injection)
    graph.add_node("coach_classify", coach.classify_intent)
    graph.add_node("wiki_man", wiki_man.research)
    graph.add_node("hype_man", hype_man.generate_hype)
    graph.add_node("critic", critic.review)
    graph.add_node("respond", coach.assemble_response)

    graph.set_entry_point("coach_guard")

    graph.add_conditional_edges("coach_guard", route_after_guard)
    graph.add_conditional_edges("coach_classify", route_after_classify)
    graph.add_conditional_edges("wiki_man", route_after_wiki_man)
    graph.add_edge("hype_man", "critic")
    graph.add_conditional_edges("critic", route_after_critic)
    graph.add_edge("respond", END)

    return graph.compile()
