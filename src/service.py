"""Serving layer loading TorchScript Two-Tower model + FAISS IndexFlatIP."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sqlalchemy.orm import Session

from src.db import UserInteraction
from src.model import load_exported_two_tower
from src.schemas import (
    CatalogItem,
    CatalogMetaResponse,
    EventType,
    InteractResponse,
    ItemSearchResponse,
    RecommendedItem,
    RecommendResponse,
    SimilarItem,
    SimilarItemsResponse,
    UserProfileResponse,
)


class RecommenderService:
    """Thread-safe local inference service for Top-K & item-to-item retrieval."""

    def __init__(self, artifacts_dir: Path, data_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir
        self.data_dir = data_dir
        self.model_loaded = False
        self.faiss_ready = False
        self.export_format: str = ""
        self.encode_user_fn: Callable[..., torch.Tensor] | None = None
        self.faiss_index: faiss.Index | None = None
        self.user_features: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None
        self.item_train_counts: np.ndarray | None = None
        self.user2idx: dict[int, int] = {}
        self.item2idx: dict[int, int] = {}
        self.idx2item: list[int] = []
        self.genre_names: list[str] = []
        self.item_catalog: dict[int, dict[str, Any]] = {}
        self.user_demographics: dict[int, dict[str, Any]] = {}
        self.popular_item_indices: list[int] = []
        self.seen_by_user: dict[int, set[int]] = {}  # raw user_id -> set of raw item_ids

    @property
    def num_users(self) -> int:
        return len(self.user2idx)

    @property
    def num_items(self) -> int:
        return len(self.idx2item)

    def load(self) -> bool:
        """Load TorchScript model, FAISS index, feature matrices, and metadata."""
        has_model = (
            (self.artifacts_dir / "two_tower.pt2").exists()
            or (self.artifacts_dir / "two_tower.pt").exists()
        )
        required = [
            self.artifacts_dir / "items.faiss",
            self.artifacts_dir / "item_embeddings.npy",
            self.artifacts_dir / "user_features.npy",
            self.artifacts_dir / "item_train_counts.npy",
            self.artifacts_dir / "metadata.json",
        ]
        if not (has_model and all(p.exists() for p in required)):
            self.model_loaded = False
            self.faiss_ready = False
            return False

        meta = json.loads((self.artifacts_dir / "metadata.json").read_text(encoding="utf-8"))
        _, self.encode_user_fn, self.export_format = load_exported_two_tower(self.artifacts_dir)
        self.faiss_index = faiss.read_index(str(self.artifacts_dir / "items.faiss"))
        self.item_embeddings = np.load(self.artifacts_dir / "item_embeddings.npy").astype(
            np.float32
        )
        self.user_features = np.load(self.artifacts_dir / "user_features.npy").astype(np.float32)
        self.item_train_counts = np.load(self.artifacts_dir / "item_train_counts.npy").astype(
            np.float32
        )

        self.user2idx = {int(k): int(v) for k, v in meta["user2idx"].items()}
        idx2user = [int(u) for u in meta["idx2user"]]
        self.item2idx = {int(k): int(v) for k, v in meta["item2idx"].items()}
        self.idx2item = [int(i) for i in meta["idx2item"]]
        self.genre_names = [str(g) for g in meta.get("genre_names", []) if g != "unknown"]
        self.item_catalog = {int(k): v for k, v in meta["item_catalog"].items()}
        self.popular_item_indices = [int(i) for i in meta["popular_item_indices"]]
        self._load_optional_user_demographics()

        # Seed seen-item filtering with strictly training-time interactions.
        self.seen_by_user = {}
        for u_idx_str, item_idxs in meta.get("train_seen", {}).items():
            raw_uid = idx2user[int(u_idx_str)]
            self.seen_by_user[raw_uid] = {self.idx2item[int(ii)] for ii in item_idxs}

        self.model_loaded = True
        self.faiss_ready = self.faiss_index.ntotal == len(self.idx2item)
        # Warm up AOT user tower once so the first live request hits steady-state latency.
        if self.model_loaded and self.encode_user_fn is not None and self.user_features is not None:
            with torch.no_grad():
                u0 = torch.tensor([0], dtype=torch.long)
                self.encode_user_fn(u0, torch.from_numpy(self.user_features[0:1]))
        return self.model_loaded and self.faiss_ready

    def sync_logged_interactions(self, pairs: list[tuple[int, int]]) -> None:
        """Merge persisted SQLite online interactions into seen-item filter cache."""
        for user_id, item_id in pairs:
            self.seen_by_user.setdefault(int(user_id), set()).add(int(item_id))

    def _require_ready(self) -> None:
        if not (
            self.model_loaded
            and self.faiss_ready
            and self.encode_user_fn is not None
            and self.faiss_index is not None
            and self.user_features is not None
            and self.item_embeddings is not None
            and self.item_train_counts is not None
        ):
            raise RuntimeError(
                "Model artifacts or FAISS index not loaded. Run `python -m src.train` first."
            )

    def recommend(
        self,
        user_id: int,
        *,
        k: int = 10,
        preferred_genres: list[str] | None = None,
    ) -> RecommendResponse:
        """Return Top-K personalized FAISS recommendations or cold-start fallback."""
        self._require_ready()
        assert self.encode_user_fn is not None
        assert self.faiss_index is not None
        assert self.user_features is not None
        assert self.item_train_counts is not None

        t0 = time.perf_counter()
        seen_raw = self.seen_by_user.get(user_id, set())

        if user_id not in self.user2idx:
            return self._cold_start_recommend(
                user_id=user_id,
                k=k,
                seen_raw=seen_raw,
                preferred_genres=preferred_genres,
                t0=t0,
            )

        u_idx = self.user2idx[user_id]
        with torch.no_grad():
            u_id_t = torch.tensor([u_idx], dtype=torch.long)
            u_feat_t = torch.from_numpy(self.user_features[u_idx : u_idx + 1])
            u_vec = self.encode_user_fn(u_id_t, u_feat_t).cpu().numpy().astype(np.float32)

        fetch_k = min(self.num_items, max(k + len(seen_raw) + 5, k))
        scores, indices = self.faiss_index.search(np.ascontiguousarray(u_vec), fetch_k)

        items: list[RecommendedItem] = []
        filtered_count = 0
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            raw_item_id = self.idx2item[int(idx)]
            if raw_item_id in seen_raw:
                filtered_count += 1
                continue
            info = self.item_catalog[raw_item_id]
            items.append(
                RecommendedItem(
                    rank=len(items) + 1,
                    item_id=raw_item_id,
                    title=str(info["title"]),
                    genres=list(info["genres"]),
                    release_year=info.get("release_year"),
                    score=round(float(score), 5),
                )
            )
            if len(items) >= k:
                break

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RecommendResponse(
            user_id=user_id,
            k=k,
            strategy="two_tower_faiss",
            cold_start=False,
            filtered_seen_count=filtered_count,
            latency_ms=latency_ms,
            items=items,
        )

    def _cold_start_recommend(
        self,
        *,
        user_id: int,
        k: int,
        seen_raw: set[int],
        preferred_genres: list[str] | None,
        t0: float,
    ) -> RecommendResponse:
        assert self.item_train_counts is not None
        max_pop = float(self.item_train_counts.max()) if self.item_train_counts.size else 1.0
        max_pop = max_pop if max_pop > 0 else 1.0

        wanted = {g.strip().lower() for g in (preferred_genres or []) if g.strip()}
        strategy = "genre_cold_start" if wanted else "popularity_cold_start"

        items: list[RecommendedItem] = []
        filtered_count = 0

        # Two-pass selection: genre matches first (by popularity), then general popularity backfill.
        passes = (True, False) if wanted else (False,)
        chosen: set[int] = set()
        for require_genre in passes:
            for item_idx in self.popular_item_indices:
                raw_item_id = self.idx2item[item_idx]
                if raw_item_id in chosen:
                    continue
                if raw_item_id in seen_raw:
                    if not require_genre or not wanted:
                        filtered_count += 1
                    continue
                info = self.item_catalog[raw_item_id]
                item_genres_low = {g.lower() for g in info["genres"]}
                if require_genre and not (wanted & item_genres_low):
                    continue
                norm_score = float(self.item_train_counts[item_idx]) / max_pop
                items.append(
                    RecommendedItem(
                        rank=len(items) + 1,
                        item_id=raw_item_id,
                        title=str(info["title"]),
                        genres=list(info["genres"]),
                        release_year=info.get("release_year"),
                        score=round(norm_score, 5),
                    )
                )
                chosen.add(raw_item_id)
                if len(items) >= k:
                    break
            if len(items) >= k:
                break

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RecommendResponse(
            user_id=user_id,
            k=k,
            strategy=strategy,  # type: ignore[arg-type]
            cold_start=True,
            filtered_seen_count=filtered_count,
            latency_ms=latency_ms,
            items=items,
        )

    def similar_items(self, item_id: int, *, k: int = 10) -> SimilarItemsResponse:
        """Retrieve nearest-neighbor items in FAISS using learned item tower embeddings."""
        self._require_ready()
        assert self.faiss_index is not None
        assert self.item_embeddings is not None

        if item_id not in self.item2idx:
            raise KeyError(f"Unknown item_id: {item_id}")

        t0 = time.perf_counter()
        item_idx = self.item2idx[item_id]
        query_vec = np.ascontiguousarray(self.item_embeddings[item_idx : item_idx + 1])
        fetch_k = min(self.num_items, k + 1)
        sims, indices = self.faiss_index.search(query_vec, fetch_k)

        items: list[SimilarItem] = []
        for sim, idx in zip(sims[0], indices[0], strict=True):
            if idx < 0:
                continue
            cand_id = self.idx2item[int(idx)]
            if cand_id == item_id:
                continue
            info = self.item_catalog[cand_id]
            items.append(
                SimilarItem(
                    rank=len(items) + 1,
                    item_id=cand_id,
                    title=str(info["title"]),
                    genres=list(info["genres"]),
                    release_year=info.get("release_year"),
                    similarity=round(float(sim), 5),
                )
            )
            if len(items) >= k:
                break

        query_info = self.item_catalog[item_id]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return SimilarItemsResponse(
            query_item_id=item_id,
            query_title=str(query_info["title"]),
            k=k,
            latency_ms=latency_ms,
            items=items,
        )

    def record_interaction(
        self,
        session: Session,
        *,
        user_id: int,
        item_id: int,
        event_type: EventType,
        rating: float | None,
    ) -> InteractResponse:
        """Persist interaction in SQLite and update in-memory seen-item cache."""
        if item_id not in self.item2idx:
            raise KeyError(f"Unknown item_id: {item_id}")

        row = UserInteraction(
            user_id=user_id,
            item_id=item_id,
            event_type=event_type,
            rating=rating,
        )
        session.add(row)
        session.commit()
        session.refresh(row)

        user_seen = self.seen_by_user.setdefault(user_id, set())
        user_seen.add(item_id)

        return InteractResponse(
            interaction_id=row.id,
            user_id=user_id,
            item_id=item_id,
            event_type=event_type,
            rating=rating,
            seen_items_for_user=len(user_seen),
        )

    def _load_optional_user_demographics(self) -> None:
        """Read MovieLens u.user demographics if present for UI user cards."""
        self.user_demographics = {}
        if self.data_dir is None:
            return
        users_file = self.data_dir / "u.user"
        if not users_file.exists():
            return
        try:
            for line in users_file.read_text(encoding="latin-1").splitlines():
                parts = line.strip().split("|")
                if len(parts) >= 4:
                    uid = int(parts[0])
                    self.user_demographics[uid] = {
                        "age": int(parts[1]),
                        "gender": parts[2],
                        "occupation": parts[3],
                    }
        except Exception:
            self.user_demographics = {}

    def _to_catalog_item(self, raw_item_id: int) -> CatalogItem:
        info = self.item_catalog[raw_item_id]
        return CatalogItem(
            item_id=raw_item_id,
            title=str(info["title"]),
            genres=list(info["genres"]),
            release_year=info.get("release_year"),
        )

    def get_catalog_meta(self) -> CatalogMetaResponse:
        """Return genres, catalog counts, popular showcase movies, and sample user IDs."""
        popular_items = [
            self._to_catalog_item(self.idx2item[idx])
            for idx in self.popular_item_indices[:12]
        ]
        all_users = sorted(self.user2idx.keys())
        preset_candidates = [1, 42, 196, 276, 405, 655]
        sample_users = [u for u in preset_candidates if u in self.user2idx]
        if len(sample_users) < 4:
            for u in all_users:
                if u not in sample_users:
                    sample_users.append(u)
                if len(sample_users) >= 4:
                    break
        return CatalogMetaResponse(
            genre_names=self.genre_names,
            total_users=self.num_users,
            total_items=self.num_items,
            export_format=self.export_format,
            popular_items=popular_items,
            sample_users=sample_users,
        )

    def search_items(self, query: str, *, limit: int = 12) -> ItemSearchResponse:
        """Search MovieLens catalog by title substring or exact numeric item ID."""
        q = query.strip().lower()
        matches: list[int] = []
        if not q:
            matches = [self.idx2item[idx] for idx in self.popular_item_indices[:limit]]
        elif q.isdigit() and int(q) in self.item_catalog:
            matches.append(int(q))

        if q:
            # Rank matches by popularity count so iconic titles appear first.
            for idx in self.popular_item_indices:
                raw_id = self.idx2item[idx]
                if raw_id in matches:
                    continue
                title = str(self.item_catalog[raw_id]["title"]).lower()
                if q in title:
                    matches.append(raw_id)
                    if len(matches) >= limit:
                        break

        items = [self._to_catalog_item(iid) for iid in matches[:limit]]
        return ItemSearchResponse(query=query, total=len(items), items=items)

    def get_user_profile(self, user_id: int) -> UserProfileResponse:
        """Return optional user demographics and a sample of previously seen items."""
        known = user_id in self.user2idx
        demo = self.user_demographics.get(user_id, {})
        seen_raw = self.seen_by_user.get(user_id, set())
        seen_sorted = sorted(
            seen_raw,
            key=lambda iid: (
                -float(self.item_train_counts[self.item2idx[iid]])
                if self.item_train_counts is not None and iid in self.item2idx
                else 0.0
            ),
        )
        sample_seen = [
            self._to_catalog_item(iid) for iid in seen_sorted[:8] if iid in self.item_catalog
        ]
        return UserProfileResponse(
            user_id=user_id,
            known=known,
            age=demo.get("age"),
            gender=demo.get("gender"),
            occupation=demo.get("occupation"),
            seen_count=len(seen_raw),
            sample_seen=sample_seen,
        )
