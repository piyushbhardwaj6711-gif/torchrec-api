"""Thin FastAPI inference and interaction-logging layer."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from src.config import Config, load_config
from src.db import (
    Database,
    load_all_interactions,
    load_recent_interactions,
    load_recent_recommendation_logs,
    ping_and_count_interactions,
    record_recommendation_log,
)
from src.schemas import (
    ActivityResponse,
    CatalogMetaResponse,
    HealthResponse,
    InteractionActivity,
    InteractRequest,
    InteractResponse,
    ItemSearchResponse,
    RecommendationActivity,
    RecommendResponse,
    SimilarItemsResponse,
    UserProfileResponse,
)
from src.service import RecommenderService

UI_DIR = Path(__file__).resolve().parent / "ui"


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

        rec_service = service or RecommenderService(
            app_cfg.artifacts_dir,
            data_dir=app_cfg.data_dir,
        )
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
    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def ui_home() -> FileResponse:
        index_path = UI_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="UI assets not found.")
        return FileResponse(index_path)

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

    @app.get("/catalog/meta", response_model=CatalogMetaResponse)
    def catalog_meta(rec: RecommenderService = Depends(get_service)) -> CatalogMetaResponse:
        return rec.get_catalog_meta()

    @app.get("/items/search", response_model=ItemSearchResponse)
    def items_search(
        q: str = Query(default="", max_length=120),
        limit: int = Query(default=12, ge=1, le=50),
        rec: RecommenderService = Depends(get_service),
    ) -> ItemSearchResponse:
        return rec.search_items(q, limit=limit)

    @app.get("/users/{user_id}", response_model=UserProfileResponse)
    def user_profile(
        user_id: int,
        rec: RecommenderService = Depends(get_service),
    ) -> UserProfileResponse:
        return rec.get_user_profile(user_id)

    @app.get("/reports")
    def reports(request: Request) -> dict[str, Any]:
        rep_dir = request.app.state.config.reports_dir
        bench_path = rep_dir / "benchmark_results.json"
        curve_path = rep_dir / "training_curve.json"
        return {
            "benchmark": (
                json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
            ),
            "training_curve": (
                json.loads(curve_path.read_text(encoding="utf-8")) if curve_path.exists() else None
            ),
        }

    @app.get("/activity", response_model=ActivityResponse)
    def activity(
        limit: int = Query(default=25, ge=1, le=100),
        session: Session = Depends(get_db),
        rec: RecommenderService = Depends(get_service),
    ) -> ActivityResponse:
        raw_interactions = load_recent_interactions(session, limit=limit)
        raw_recs = load_recent_recommendation_logs(session, limit=limit)
        interactions = [
            InteractionActivity(
                id=row.id,
                user_id=row.user_id,
                item_id=row.item_id,
                item_title=str(
                    rec.item_catalog.get(row.item_id, {}).get("title", f"Item #{row.item_id}")
                ),
                event_type=row.event_type,
                rating=row.rating,
                created_at=row.created_at.isoformat(),
            )
            for row in raw_interactions
        ]
        recommendations = [
            RecommendationActivity(
                id=row.id,
                user_id=row.user_id,
                k=row.k,
                strategy=row.strategy,
                cold_start=row.cold_start,
                item_count=len(json.loads(row.item_ids_json or "[]")),
                latency_ms=round(float(row.latency_ms), 3),
                created_at=row.created_at.isoformat(),
            )
            for row in raw_recs
        ]
        return ActivityResponse(interactions=interactions, recommendations=recommendations)

    return app


app = create_app()
