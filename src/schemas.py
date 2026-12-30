"""Pydantic v2 request and response schemas for torchrec-api."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EventType = Literal["click", "view", "like", "rating"]


class HealthResponse(BaseModel):
    """Service readiness status returned by GET /health."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    faiss_index_ready: bool
    db_ok: bool
    num_users: int = Field(ge=0)
    num_items: int = Field(ge=0)
    interactions_logged: int = Field(ge=0)


class RecommendedItem(BaseModel):
    """Single recommended item returned by GET /recommend/{user_id}."""

    rank: int = Field(ge=1)
    item_id: int
    title: str
    genres: list[str]
    release_year: int | None = None
    score: float


class RecommendResponse(BaseModel):
    """Top-K personalized or cold-start recommendation response."""

    user_id: int
    k: int = Field(ge=1)
    strategy: Literal["two_tower_faiss", "popularity_cold_start", "genre_cold_start"]
    cold_start: bool
    filtered_seen_count: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    items: list[RecommendedItem]


class InteractRequest(BaseModel):
    """Payload for logging a new user-item interaction via POST /interact."""

    user_id: int = Field(ge=1)
    item_id: int = Field(ge=1)
    event_type: EventType = "click"
    rating: float | None = Field(default=None, ge=1.0, le=5.0)


class InteractResponse(BaseModel):
    """Confirmation payload returned by POST /interact."""

    interaction_id: int
    user_id: int
    item_id: int
    event_type: EventType
    rating: float | None = None
    seen_items_for_user: int = Field(ge=1)


class SimilarItem(BaseModel):
    """Single nearest-neighbor movie returned by GET /similar-items/{item_id}."""

    rank: int = Field(ge=1)
    item_id: int
    title: str
    genres: list[str]
    release_year: int | None = None
    similarity: float


class SimilarItemsResponse(BaseModel):
    """Item-to-item nearest-neighbor retrieval response."""

    query_item_id: int
    query_title: str
    k: int = Field(ge=1)
    latency_ms: float = Field(ge=0.0)
    items: list[SimilarItem]
