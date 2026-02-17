from typing import Dict, List, Literal, Optional, TypedDict


class AgentState(TypedDict):
    original_query: str
    intent: Optional[Literal["factual", "hype", "unclassifiable"]]
    is_safe_input: bool
    retrieved_documents: List[Dict]
    wiki_man_response: Optional[str]
    hype_post: Optional[str]
    critic_feedback: Optional[str]
    revision_count: int
    final_response: Optional[str]
    routing_path: List[str]
    metadata: Dict
    has_data_error: bool
