"""SQLAlchemy 2.0 SQLite models for user interactions and recommendation logs."""

from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """Base declarative ORM class."""


class UserInteraction(Base):
    """Online user-item interaction logged via POST /interact."""

    __tablename__ = "user_interactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    item_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False, default="click")
    rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class RecommendationLog(Base):
    """Audit log of served Top-K recommendation responses."""

    __tablename__ = "recommendation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    k: Mapped[int] = mapped_column(Integer, nullable=False)
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    cold_start: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    item_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )


class Database:
    """Manages SQLAlchemy engine, sessions, and table initialization."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        connect_args: dict[str, Any] = {}
        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        self.engine: Engine = create_engine(
            database_url,
            connect_args=connect_args,
            future=True,
            pool_pre_ping=True,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def create_tables(self) -> None:
        """Create database tables if absent."""
        Base.metadata.create_all(bind=self.engine)

    def session(self) -> Generator[Session, None, None]:
        """Yield a managed SQLAlchemy session."""
        with self.SessionLocal() as db:
            yield db

    def dispose(self) -> None:
        """Close pooled connections cleanly."""
        self.engine.dispose()


def ping_and_count_interactions(session: Session) -> tuple[bool, int]:
    """Verify DB readability and return count of logged online interactions."""
    try:
        rows = session.scalars(select(UserInteraction.id)).all()
        return True, len(rows)
    except Exception:
        return False, 0


def load_all_interactions(session: Session) -> list[tuple[int, int]]:
    """Return all (user_id, item_id) pairs logged via POST /interact."""
    rows = session.execute(select(UserInteraction.user_id, UserInteraction.item_id)).all()
    return [(int(u), int(i)) for u, i in rows]


def record_recommendation_log(
    session: Session,
    *,
    user_id: int,
    k: int,
    strategy: str,
    cold_start: bool,
    item_ids: list[int],
    latency_ms: float,
) -> None:
    """Persist a served recommendation batch."""
    session.add(
        RecommendationLog(
            user_id=user_id,
            k=k,
            strategy=strategy,
            cold_start=cold_start,
            item_ids_json=json.dumps(item_ids),
            latency_ms=latency_ms,
        )
    )
    session.commit()


def load_recent_interactions(session: Session, limit: int = 25) -> list[UserInteraction]:
    """Return newest UserInteraction rows."""
    stmt = select(UserInteraction).order_by(UserInteraction.id.desc()).limit(limit)
    return list(session.scalars(stmt).all())


def load_recent_recommendation_logs(session: Session, limit: int = 25) -> list[RecommendationLog]:
    """Return newest RecommendationLog rows."""
    stmt = select(RecommendationLog).order_by(RecommendationLog.id.desc()).limit(limit)
    return list(session.scalars(stmt).all())
