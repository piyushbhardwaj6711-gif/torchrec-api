"""MovieLens 100K loader, leak-free chronological split, encoders, and PyTorch Dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

_YEAR_RE = re.compile(r"\((\d{4})\)")


@dataclass(frozen=True)
class MovieLensBundle:
    """Preprocessed MovieLens 100K split, metadata, and normalized feature tensors."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    user2idx: dict[int, int]
    idx2user: list[int]
    item2idx: dict[int, int]
    idx2item: list[int]
    user_features: np.ndarray  # [num_users, user_feat_dim], float32
    item_features: np.ndarray  # [num_items, item_feat_dim], float32
    item_train_counts: np.ndarray  # [num_items], float32
    item_sampling_probs: np.ndarray  # [num_items], float32 (smoothed train frequencies)
    train_seen: dict[int, set[int]]  # user_idx -> set of item_idx seen <= user's last train ts
    train_pos: dict[int, set[int]]  # user_idx -> set of positive train item_idx
    val_seen: dict[int, set[int]]  # user_idx -> train_seen | {val_item}
    genre_names: list[str]
    item_catalog: dict[str, dict[str, Any]]  # str(item_id) -> title, genres, release_year
    num_users: int
    num_items: int


def _parse_release_year(release_date: Any, title: str) -> float | None:
    if isinstance(release_date, str) and len(release_date) >= 4:
        tail = release_date.strip()[-4:]
        if tail.isdigit():
            return float(tail)
    match = _YEAR_RE.search(title)
    if match:
        return float(match.group(1))
    return None


def load_raw_movielens(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Read MovieLens 100K raw tables (`u.data`, `u.user`, `u.item`, `u.genre`)."""
    ratings = pd.read_csv(
        data_dir / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )
    users = pd.read_csv(
        data_dir / "u.user",
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
    )
    genres_df = pd.read_csv(
        data_dir / "u.genre",
        sep="|",
        names=["genre", "genre_id"],
        encoding="latin-1",
    ).dropna(subset=["genre"])
    genre_names = genres_df.sort_values("genre_id")["genre"].astype(str).tolist()

    item_cols = [
        "item_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        *genre_names,
    ]
    items = pd.read_csv(
        data_dir / "u.item",
        sep="|",
        names=item_cols,
        encoding="latin-1",
    )
    return ratings, users, items, genre_names


def chronological_leave_last_out(
    ratings: pd.DataFrame,
    *,
    positive_rating_threshold: float = 4.0,
    min_user_positives: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, int]]:
    """Split each user's positive interactions chronologically (train / val / test).

    For users with at least `min_user_positives` positive interactions:
    - last 1 interaction -> test
    - second-to-last 1 interaction -> val
    - all earlier positive interactions -> train
    Users with fewer positives go entirely into train.
    """
    positives = (
        ratings.loc[ratings["rating"] >= positive_rating_threshold]
        .sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    user_max_train_ts: dict[int, int] = {}

    for uid, group in positives.groupby("user_id", sort=True):
        if len(group) >= min_user_positives:
            train_g = group.iloc[:-2]
            val_g = group.iloc[-2:-1]
            test_g = group.iloc[-1:]
            train_parts.append(train_g)
            val_parts.append(val_g)
            test_parts.append(test_g)
            user_max_train_ts[int(uid)] = int(train_g["timestamp"].max())
        else:
            train_parts.append(group)
            user_max_train_ts[int(uid)] = int(group["timestamp"].max())

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else positives.iloc[:0]
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else positives.iloc[:0]
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else positives.iloc[:0]
    return train_df, val_df, test_df, user_max_train_ts


def prepare_movielens_bundle(
    data_dir: Path,
    *,
    positive_rating_threshold: float = 4.0,
    min_user_positives: int = 3,
) -> MovieLensBundle:
    """Load, split chronologically, and encode leak-free user/item feature matrices."""
    ratings, users, items, genre_names = load_raw_movielens(data_dir)
    train_raw, val_raw, test_raw, user_max_train_ts = chronological_leave_last_out(
        ratings,
        positive_rating_threshold=positive_rating_threshold,
        min_user_positives=min_user_positives,
    )

    # Index mappings built from the full catalog tables (IDs only; no future interaction leakage).
    idx2user = sorted(int(u) for u in users["user_id"].unique())
    user2idx = {uid: i for i, uid in enumerate(idx2user)}
    idx2item = sorted(int(it) for it in items["item_id"].unique())
    item2idx = {iid: i for i, iid in enumerate(idx2item)}

    num_users = len(idx2user)
    num_items = len(idx2item)

    def _map_df(df: pd.DataFrame) -> pd.DataFrame:
        mapped = df.copy()
        mapped["user_idx"] = mapped["user_id"].map(user2idx).astype(np.int64)
        mapped["item_idx"] = mapped["item_id"].map(item2idx).astype(np.int64)
        return mapped

    train_df = _map_df(train_raw)
    val_df = _map_df(val_raw)
    test_df = _map_df(test_raw)

    # User metadata features: standardized age (fit on train users), one-hot gender & occupation.
    train_user_ids = set(train_df["user_id"].astype(int).unique())
    users_sorted = users.sort_values("user_id").reset_index(drop=True)
    train_ages = users_sorted.loc[users_sorted["user_id"].isin(train_user_ids), "age"].astype(float)
    age_mean = float(train_ages.mean()) if len(train_ages) else 30.0
    age_std = float(train_ages.std(ddof=0)) if len(train_ages) else 10.0
    age_std = age_std if age_std > 1e-6 else 1.0

    occupations = sorted(users_sorted["occupation"].astype(str).unique().tolist())
    occ_to_idx = {occ: i for i, occ in enumerate(occupations)}
    user_feat_dim = 1 + 2 + len(occupations)
    user_features = np.zeros((num_users, user_feat_dim), dtype=np.float32)
    for row in users_sorted.itertuples(index=False):
        u_idx = user2idx[int(row.user_id)]
        user_features[u_idx, 0] = (float(row.age) - age_mean) / age_std
        gender_col = 1 if str(row.gender).upper() == "M" else 2
        user_features[u_idx, gender_col] = 1.0
        user_features[u_idx, 3 + occ_to_idx[str(row.occupation)]] = 1.0

    # Item metadata features: multi-hot genres + standardized release year (fit on train items).
    items_sorted = items.sort_values("item_id").reset_index(drop=True)
    train_item_ids = set(train_df["item_id"].astype(int).unique())
    years_raw: list[float | None] = [
        _parse_release_year(row.release_date, str(row.title))
        for row in items_sorted.itertuples(index=False)
    ]
    train_years = [
        y
        for y, iid in zip(years_raw, items_sorted["item_id"].astype(int), strict=True)
        if y is not None and iid in train_item_ids
    ]
    year_median = float(np.median(train_years)) if train_years else 1995.0
    year_filled = np.array(
        [y if y is not None else year_median for y in years_raw],
        dtype=np.float32,
    )
    train_year_mask = items_sorted["item_id"].astype(int).isin(train_item_ids).to_numpy()
    year_mean = float(year_filled[train_year_mask].mean()) if train_year_mask.any() else 1995.0
    year_std = float(year_filled[train_year_mask].std()) if train_year_mask.any() else 10.0
    year_std = year_std if year_std > 1e-6 else 1.0

    genre_mat = items_sorted[genre_names].fillna(0).to_numpy(dtype=np.float32)
    year_scaled = ((year_filled - year_mean) / year_std).reshape(-1, 1).astype(np.float32)
    item_features = np.concatenate([genre_mat, year_scaled], axis=1)

    item_catalog: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(items_sorted.itertuples(index=False)):
        item_genres = [g for g, flag in zip(genre_names, genre_mat[row_idx], strict=True) if flag]
        year_val = int(round(years_raw[row_idx])) if years_raw[row_idx] is not None else None
        item_catalog[str(int(row.item_id))] = {
            "item_id": int(row.item_id),
            "title": str(row.title),
            "genres": item_genres,
            "release_year": year_val,
        }

    # Popularity counts strictly from training positives.
    item_train_counts = np.zeros(num_items, dtype=np.float32)
    for item_idx in train_df["item_idx"].to_numpy():
        item_train_counts[int(item_idx)] += 1.0
    # Smoothed unigram distribution for log-Q popularity bias correction in InfoNCE.
    smoothed = item_train_counts + 1.0
    item_sampling_probs = (smoothed / smoothed.sum()).astype(np.float32)

    # Leak-free seen-item sets: strictly items interacted with <= user's last training timestamp.
    train_seen: dict[int, set[int]] = {i: set() for i in range(num_users)}
    for row in ratings.itertuples(index=False):
        uid = int(row.user_id)
        max_ts = user_max_train_ts.get(uid)
        if max_ts is not None and int(row.timestamp) <= max_ts:
            train_seen[user2idx[uid]].add(item2idx[int(row.item_id)])

    train_pos: dict[int, set[int]] = {i: set() for i in range(num_users)}
    for row in train_df.itertuples(index=False):
        train_pos[int(row.user_idx)].add(int(row.item_idx))

    val_seen: dict[int, set[int]] = {u: set(s) for u, s in train_seen.items()}
    for row in val_df.itertuples(index=False):
        val_seen[int(row.user_idx)].add(int(row.item_idx))

    return MovieLensBundle(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        user2idx=user2idx,
        idx2user=idx2user,
        item2idx=item2idx,
        idx2item=idx2item,
        user_features=user_features,
        item_features=item_features,
        item_train_counts=item_train_counts,
        item_sampling_probs=item_sampling_probs,
        train_seen=train_seen,
        train_pos=train_pos,
        val_seen=val_seen,
        genre_names=genre_names,
        item_catalog=item_catalog,
        num_users=num_users,
        num_items=num_items,
    )


class ImplicitInteractionDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset returning (user_idx, pos_item_idx, sampled_neg_item_idx)."""

    def __init__(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
        num_items: int,
        user_positives: dict[int, set[int]],
        *,
        seed: int = 42,
    ) -> None:
        self.user_indices = torch.tensor(np.array(user_indices, copy=True), dtype=torch.long)
        self.item_indices = torch.tensor(np.array(item_indices, copy=True), dtype=torch.long)
        self.num_items = num_items
        self.user_positives = user_positives
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.user_indices.shape[0])

    def _sample_negative(self, user_idx: int) -> int:
        positives = self.user_positives.get(user_idx, set())
        for _ in range(20):
            cand = int(self._rng.integers(0, self.num_items))
            if cand not in positives:
                return cand
        # Deterministic fallback if user interacted with nearly entire catalog
        for cand in range(self.num_items):
            if cand not in positives:
                return cand
        return 0

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self.user_indices[idx]
        pos = self.item_indices[idx]
        neg = torch.tensor(self._sample_negative(int(u.item())), dtype=torch.long)
        return u, pos, neg


def compute_ranking_metrics(
    score_matrix: np.ndarray,
    eval_df: pd.DataFrame,
    seen_map: dict[int, set[int]],
    *,
    k: int = 10,
) -> dict[str, float]:
    """Compute full-catalog Recall@K, NDCG@K, HitRate@K, MRR@K, and Catalog Coverage@K."""
    if eval_df.empty:
        return {
            f"recall_at_{k}": 0.0,
            f"ndcg_at_{k}": 0.0,
            f"hit_rate_at_{k}": 0.0,
            f"mrr_at_{k}": 0.0,
            f"catalog_coverage_at_{k}": 0.0,
        }

    num_items = score_matrix.shape[1]
    recalls: list[float] = []
    ndcgs: list[float] = []
    hits: list[float] = []
    mrrs: list[float] = []
    recommended_items: set[int] = set()

    for user_idx, group in eval_df.groupby("user_idx", sort=True):
        u = int(user_idx)
        targets = set(int(i) for i in group["item_idx"].to_numpy())
        scores = score_matrix[u].copy()
        for seen_item in seen_map.get(u, set()):
            if seen_item not in targets:
                scores[seen_item] = -1e9

        k_eff = min(k, num_items)
        top_part = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_k = top_part[np.argsort(-scores[top_part])]
        recommended_items.update(int(i) for i in top_k)

        hit_count = sum(1 for item in top_k if int(item) in targets)
        recalls.append(hit_count / len(targets))
        hits.append(1.0 if hit_count > 0 else 0.0)

        dcg = 0.0
        first_rr = 0.0
        for rank_idx, item in enumerate(top_k, start=1):
            if int(item) in targets:
                dcg += 1.0 / np.log2(rank_idx + 1.0)
                if first_rr == 0.0:
                    first_rr = 1.0 / rank_idx
        ideal_len = min(len(targets), k_eff)
        idcg = sum(1.0 / np.log2(r + 1.0) for r in range(1, ideal_len + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        mrrs.append(first_rr)

    return {
        f"recall_at_{k}": float(np.mean(recalls)),
        f"ndcg_at_{k}": float(np.mean(ndcgs)),
        f"hit_rate_at_{k}": float(np.mean(hits)),
        f"mrr_at_{k}": float(np.mean(mrrs)),
        f"catalog_coverage_at_{k}": len(recommended_items) / float(num_items),
    }
