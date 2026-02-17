from dataclasses import dataclass
from typing import Dict, List, Literal, Optional


@dataclass
class DocumentMetadata:
    source: str  # e.g., "kaggle-premier-league-2023"
    date_range: str  # e.g., "2020-2023"
    competition: str  # e.g., "Premier League"
    data_type: str  # e.g., "match_narrative", "club_history", "player_profile"


@dataclass
class SoccerDocument:
    content: str
    metadata: DocumentMetadata


@dataclass
class TeamStanding:
    position: int
    team: str
    played: int
    won: int
    drawn: int
    lost: int
    goals_for: int
    goals_against: int
    points: int


@dataclass
class StandingsResponse:
    competition: str
    season: str
    table: List[TeamStanding]


@dataclass
class Fixture:
    home_team: str
    away_team: str
    date: str
    venue: Optional[str]


@dataclass
class FixtureResponse:
    competition: str
    fixtures: List[Fixture]


@dataclass
class MatchResult:
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    date: str
    competition: str


@dataclass
class GoldenTestCase:
    query: str
    expected_intent: Literal["factual", "hype"]
    expected_answer_keywords: List[str]
    expected_tool: Optional[Literal["rag", "api", "both"]]
    is_edge_case: bool
    category: str  # e.g., "factual", "hype", "no_data", "ambiguous"
    force_intent: Optional[Literal["factual", "hype"]] = None  # Simulates /hype command


@dataclass
class InteractionLog:
    query: str
    classified_intent: str
    routing_path: List[str]
    retrieved_documents: List[Dict]
    final_response: str
    relevance_score: Optional[float]
    revision_cycles: int
    escalated_to_fallback: bool
    timestamp: str
