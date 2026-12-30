"""Thin FastAPI inference and interaction-logging layer."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from src.config import Config, load_config
from src.db import (
    Database,
    load_all_interactions,
    ping_and_count_interactions,
    record_recommendation_log,
)
from src.schemas import (
    HealthResponse,
    InteractRequest,
    InteractResponse,
    RecommendResponse,
    SimilarItemsResponse,
)
from src.service import RecommenderService


def create_app(
    cfg: Config | None = None,
    *,
    service: RecommenderService | None = None,
) -> FastAPI:
    """Create configured FastAPI app with isolated DB and recommender state."""
    app_cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(app_cfg.database_url)
        db.create_tables()

        rec_service = service or RecommenderService(app_cfg.artifacts_dir)
        if not rec_service.model_loaded:
            rec_service.load()
        with db.SessionLocal() as session:
            rec_service.sync_logged_interactions(load_all_interactions(session))

        app.state.config = app_cfg
        app.state.db = db
        app.state.service = rec_service
        yield
        db.dispose()

    app = FastAPI(
        title="torchrec-api",
        version="0.1.0",
        description=(
            "100% local PyTorch Two-Tower Neural Recommender & FAISS Top-K Retrieval API "
            "trained from scratch on MovieLens 100K (zero LLMs, zero API keys)."
        ),
        lifespan=lifespan,
    )

    def get_db(request: Request):
        yield from request.app.state.db.session()

    def get_service(request: Request) -> RecommenderService:
        return request.app.state.service

    @app.get("/health", response_model=HealthResponse)
    def health(
        session: Session = Depends(get_db),
        rec: RecommenderService = Depends(get_service),
    ) -> HealthResponse:
        db_ok, interactions_logged = ping_and_count_interactions(session)
        ready = rec.model_loaded and rec.faiss_ready and db_ok
        return HealthResponse(
            status="ok" if ready else "degraded",
            model_loaded=rec.model_loaded,
            faiss_index_ready=rec.faiss_ready,
            db_ok=db_ok,
            num_users=rec.num_users,
            num_items=rec.num_items,
            interactions_logged=interactions_logged,
        )

    @app.get("/recommend/{user_id}", response_model=RecommendResponse)
    def recommend(
        user_id: int,
        k: int = Query(default=10, ge=1, le=100),
        genres: str | None = Query(
            default=None,
            description="Optional comma-separated genres for cold-start fallback.",
        ),
        session: Session = Depends(get_db),
        rec: RecommenderService = Depends(get_service),
    ) -> RecommendResponse:
        preferred = [g.strip() for g in genres.split(",")] if genres else None
        try:
            resp = rec.recommend(user_id=user_id, k=k, preferred_genres=preferred)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        record_recommendation_log(
            session,
            user_id=user_id,
            k=k,
            strategy=resp.strategy,
            cold_start=resp.cold_start,
            item_ids=[item.item_id for item in resp.items],
            latency_ms=resp.latency_ms,
        )
        return resp

    @app.post("/interact", response_model=InteractResponse, status_code=status.HTTP_201_CREATED)
    def interact(
        payload: InteractRequest,
        session: Session = Depends(get_db),
        rec: RecommenderService = Depends(get_service),
    ) -> InteractResponse:
        try:
            return rec.record_interaction(
                session,
                user_id=payload.user_id,
                item_id=payload.item_id,
                event_type=payload.event_type,
                rating=payload.rating,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.get("/similar-items/{item_id}", response_model=SimilarItemsResponse)
    def similar_items(
        item_id: int,
        k: int = Query(default=10, ge=1, le=100),
        rec: RecommenderService = Depends(get_service),
    ) -> SimilarItemsResponse:
        try:
            return rec.similar_items(item_id=item_id, k=k)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return app


app = create_app()
