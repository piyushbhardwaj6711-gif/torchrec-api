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


class CatalogItem(BaseModel):
    """Movie catalog summary used by search and featured UI rails."""

    item_id: int
    title: str
    genres: list[str]
    release_year: int | None = None


class CatalogMetaResponse(BaseModel):
    """Metadata used to power the interactive web UI."""

    genre_names: list[str]
    total_users: int = Field(ge=0)
    total_items: int = Field(ge=0)
    export_format: str = ""
    popular_items: list[CatalogItem]
    sample_users: list[int]


class ItemSearchResponse(BaseModel):
    """Search results for live autocomplete in Similar Movies."""

    query: str
    total: int = Field(ge=0)
    items: list[CatalogItem]


class UserProfileResponse(BaseModel):
    """Lightweight user demographics and seen-history preview."""

    user_id: int
    known: bool
    age: int | None = None
    gender: str | None = None
    occupation: str | None = None
    seen_count: int = Field(ge=0)
    sample_seen: list[CatalogItem]


class InteractionActivity(BaseModel):
    """Recent online interaction row formatted for the Activity tab."""

    id: int
    user_id: int
    item_id: int
    item_title: str
    event_type: str
    rating: float | None = None
    created_at: str


class RecommendationActivity(BaseModel):
    """Recent served recommendation row formatted for the Activity tab."""

    id: int
    user_id: int
    k: int
    strategy: str
    cold_start: bool
    item_count: int
    latency_ms: float
    created_at: str


class ActivityResponse(BaseModel):
    """Combined SQLite activity feed for the UI."""

    interactions: list[InteractionActivity]
    recommendations: list[RecommendationActivity]
