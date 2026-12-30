"""Tests for leak-free chronological splitting, negative sampling, and ranking metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import (
    ImplicitInteractionDataset,
    compute_ranking_metrics,
    prepare_movielens_bundle,
)


def _write_mini_movielens(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    genres = ["unknown", "Action", "Comedy", "Drama", "Sci-Fi"]
    (root / "u.genre").write_text(
        "\n".join(f"{g}|{i}" for i, g in enumerate(genres)) + "\n",
        encoding="latin-1",
    )

    users = [
        "1|25|M|engineer|10001",
        "2|34|F|scientist|94105",
        "3|19|M|student|02139",
        "4|45|F|educator|60601",
    ]
    (root / "u.user").write_text("\n".join(users) + "\n", encoding="latin-1")

    items = [
        "1|Alpha (1995)|01-Jan-1995||http://x|0|1|0|0|1",
        "2|Beta (1996)|01-Jan-1996||http://x|0|0|1|0|0",
        "3|Gamma (1994)|01-Jan-1994||http://x|0|1|0|1|0",
        "4|Delta (1997)|01-Jan-1997||http://x|0|0|1|1|0",
        "5|Epsilon (1998)|01-Jan-1998||http://x|0|1|0|0|1",
        "6|Zeta (1993)|01-Jan-1993||http://x|0|0|0|1|0",
        "7|Eta (1992)|01-Jan-1992||http://x|0|1|1|0|0",
        "8|Theta (1991)|01-Jan-1991||http://x|0|0|0|0|1",
    ]
    (root / "u.item").write_text("\n".join(items) + "\n", encoding="latin-1")

    ratings_rows: list[str] = []
    # User 1..3 have 5 positives chronologically plus 1 early low rating; user 4 has only 2.
    for uid in (1, 2, 3):
        ratings_rows.append(f"{uid}\t8\t2\t{100 + uid}")  # low rating early
        for step, iid in enumerate((1, 2, 3, 4, 5), start=1):
            ratings_rows.append(f"{uid}\t{iid}\t4\t{200 + step * 10 + uid}")
    # Late low rating AFTER test timestamp must NOT enter train_seen!
    ratings_rows.append("1\t7\t1\t999")
    # User 4 has only 2 positives -> stays entirely in train
    ratings_rows.append("4\t1\t5\t300")
    ratings_rows.append("4\t6\t4\t310")
    (root / "u.data").write_text("\n".join(ratings_rows) + "\n", encoding="latin-1")
    return root


def test_chronological_split_is_leak_free(tmp_path: Path) -> None:
    data_dir = _write_mini_movielens(tmp_path / "ml")
    bundle = prepare_movielens_bundle(data_dir, positive_rating_threshold=4.0)

    assert len(bundle.val_df) == 3
    assert len(bundle.test_df) == 3
    # Users 1,2,3 contribute 3 train positives each; user 4 contributes 2 -> 11 total.
    assert len(bundle.train_df) == 11

    for uid in (1, 2, 3):
        u_idx = bundle.user2idx[uid]
        tr = bundle.train_df[bundle.train_df["user_idx"] == u_idx]
        va = bundle.val_df[bundle.val_df["user_idx"] == u_idx]
        te = bundle.test_df[bundle.test_df["user_idx"] == u_idx]
        assert int(tr["timestamp"].max()) <= int(va["timestamp"].min())
        assert int(va["timestamp"].max()) <= int(te["timestamp"].min())

        tr_items = set(tr["item_idx"])
        va_items = set(va["item_idx"])
        te_items = set(te["item_idx"])
        assert tr_items.isdisjoint(va_items)
        assert tr_items.isdisjoint(te_items)
        assert va_items.isdisjoint(te_items)

        # train_seen must NOT contain val/test items or future low ratings
        assert va_items.isdisjoint(bundle.train_seen[u_idx])
        assert te_items.isdisjoint(bundle.train_seen[u_idx])
        assert te_items.isdisjoint(bundle.val_seen[u_idx])
        if uid == 1:
            assert bundle.item2idx[7] not in bundle.train_seen[u_idx]
            assert bundle.item2idx[8] in bundle.train_seen[u_idx]


def test_negative_sampler_never_returns_positive(tmp_path: Path) -> None:
    data_dir = _write_mini_movielens(tmp_path / "ml")
    bundle = prepare_movielens_bundle(data_dir)
    ds = ImplicitInteractionDataset(
        bundle.train_df["user_idx"].to_numpy(),
        bundle.train_df["item_idx"].to_numpy(),
        num_items=bundle.num_items,
        user_positives=bundle.train_pos,
        seed=7,
    )
    assert len(ds) == len(bundle.train_df)
    for i in range(len(ds)):
        u, pos, neg = ds[i]
        u_int = int(u.item())
        assert int(pos.item()) in bundle.train_pos[u_int]
        assert int(neg.item()) not in bundle.train_pos[u_int]


def test_compute_ranking_metrics_exact_values() -> None:
    # 2 users, 5 items; user 0 target=item 2 (#1 after masking item 0), user 1 target=item 4 (#2)
    scores = np.array(
        [
            [10.0, 2.0, 5.0, 1.0, 0.0],
            [0.0, 9.0, 1.0, 3.0, 4.0],
        ],
        dtype=np.float32,
    )
    eval_df = pd.DataFrame({"user_idx": [0, 1], "item_idx": [2, 4]})
    seen = {0: {0}, 1: set()}
    metrics = compute_ranking_metrics(scores, eval_df, seen, k=2)
    assert metrics["recall_at_2"] == 1.0
    assert metrics["hit_rate_at_2"] == 1.0
    expected_ndcg = (1.0 + 1.0 / np.log2(3.0)) / 2.0
    assert abs(metrics["ndcg_at_2"] - expected_ndcg) < 1e-6
    assert abs(metrics["mrr_at_2"] - 0.75) < 1e-6
    # Recommended sets: user0 -> {2,1}, user1 -> {1,4} => 3 unique / 5 items
    assert abs(metrics["catalog_coverage_at_2"] - 0.6) < 1e-6
