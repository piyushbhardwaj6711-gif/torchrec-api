"""3-way benchmark: Global Popularity vs TruncatedSVD vs PyTorch Two-Tower (FAISS)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import faiss
import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.config import Config, load_config
from src.dataset import compute_ranking_metrics, prepare_movielens_bundle
from src.model import load_exported_two_tower


def _measure_single_user_latency(
    fn,
    user_indices: list[int],
    *,
    warmup: int = 10,
) -> tuple[float, float]:
    """Measure p50 and p95 single-user Top-K inference latency in milliseconds."""
    for u in user_indices[:warmup]:
        fn(u)
    latencies: list[float] = []
    for u in user_indices:
        t0 = time.perf_counter()
        fn(u)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return (
        round(float(np.percentile(latencies, 50)), 3),
        round(float(np.percentile(latencies, 95)), 3),
    )


def _top_k_excluding_seen(scores: np.ndarray, seen: set[int], k: int) -> np.ndarray:
    s = scores.copy()
    for item_idx in seen:
        s[item_idx] = -1e9
    k_eff = min(k, s.shape[0])
    part = np.argpartition(-s, k_eff - 1)[:k_eff]
    return part[np.argsort(-s[part])]


def run_benchmark(cfg: Config | None = None) -> dict[str, Any]:
    """Evaluate Popularity, TruncatedSVD, and exported Two-Tower+FAISS on the held-out test set."""
    cfg = cfg or load_config()
    k = cfg.top_k

    has_model = (
        (cfg.artifacts_dir / "two_tower.pt2").exists()
        or (cfg.artifacts_dir / "two_tower.pt").exists()
    )
    faiss_path = cfg.artifacts_dir / "items.faiss"
    if not (has_model and faiss_path.exists()):
        raise FileNotFoundError(
            f"Missing trained artifacts in {cfg.artifacts_dir}. Run `python -m src.train` first."
        )

    bundle = prepare_movielens_bundle(
        cfg.data_dir,
        positive_rating_threshold=cfg.positive_rating_threshold,
        min_user_positives=cfg.min_user_positives_for_split,
    )
    test_users = sorted(int(u) for u in bundle.test_df["user_idx"].unique())
    num_users = bundle.num_users
    num_items = bundle.num_items

    results: list[dict[str, Any]] = []

    # --- Baseline 1: Global Popularity (training positive counts only) ---
    pop_vec = bundle.item_train_counts.astype(np.float32)
    pop_scores = np.broadcast_to(pop_vec.reshape(1, -1), (num_users, num_items))
    pop_metrics = compute_ranking_metrics(pop_scores, bundle.test_df, bundle.val_seen, k=k)
    pop_p50, pop_p95 = _measure_single_user_latency(
        lambda u: _top_k_excluding_seen(pop_vec, bundle.val_seen.get(u, set()), k),
        test_users,
    )
    results.append(
        {
            "model": "Global Popularity",
            "type": "baseline_popularity",
            "recall_at_10": round(pop_metrics[f"recall_at_{k}"], 4),
            "ndcg_at_10": round(pop_metrics[f"ndcg_at_{k}"], 4),
            "hit_rate_at_10": round(pop_metrics[f"hit_rate_at_{k}"], 4),
            "mrr_at_10": round(pop_metrics[f"mrr_at_{k}"], 4),
            "catalog_coverage_at_10": round(pop_metrics[f"catalog_coverage_at_{k}"], 4),
            "p50_latency_ms": pop_p50,
            "p95_latency_ms": pop_p95,
        }
    )

    # --- Baseline 2: TruncatedSVD / Matrix Factorization (scikit-learn) ---
    rows = bundle.train_df["user_idx"].to_numpy(dtype=np.int64)
    cols = bundle.train_df["item_idx"].to_numpy(dtype=np.int64)
    vals = np.ones(len(rows), dtype=np.float32)
    train_mat = sparse.csr_matrix((vals, (rows, cols)), shape=(num_users, num_items))

    n_comp = min(cfg.svd_components, min(num_users, num_items) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=cfg.seed)
    t_svd_fit = time.perf_counter()
    user_factors = svd.fit_transform(train_mat).astype(np.float32)
    svd_fit_s = round(time.perf_counter() - t_svd_fit, 2)
    item_factors = svd.components_.T.astype(np.float32)  # [num_items, n_comp]

    svd_scores = user_factors @ item_factors.T
    svd_metrics = compute_ranking_metrics(svd_scores, bundle.test_df, bundle.val_seen, k=k)
    svd_p50, svd_p95 = _measure_single_user_latency(
        lambda u: _top_k_excluding_seen(
            user_factors[u] @ item_factors.T,
            bundle.val_seen.get(u, set()),
            k,
        ),
        test_users,
    )
    results.append(
        {
            "model": f"TruncatedSVD (rank={n_comp})",
            "type": "baseline_svd",
            "fit_seconds": svd_fit_s,
            "recall_at_10": round(svd_metrics[f"recall_at_{k}"], 4),
            "ndcg_at_10": round(svd_metrics[f"ndcg_at_{k}"], 4),
            "hit_rate_at_10": round(svd_metrics[f"hit_rate_at_{k}"], 4),
            "mrr_at_10": round(svd_metrics[f"mrr_at_{k}"], 4),
            "catalog_coverage_at_10": round(svd_metrics[f"catalog_coverage_at_{k}"], 4),
            "p50_latency_ms": svd_p50,
            "p95_latency_ms": svd_p95,
        }
    )

    # --- Model 3: Exported PyTorch Two-Tower + FAISS IndexFlatIP ---
    _, encode_user_fn, export_fmt = load_exported_two_tower(cfg.artifacts_dir)
    faiss_index = faiss.read_index(str(faiss_path))
    item_embeddings = np.load(cfg.artifacts_dir / "item_embeddings.npy").astype(np.float32)
    user_features_t = torch.from_numpy(bundle.user_features)

    with torch.no_grad():
        all_u_idx = torch.arange(num_users, dtype=torch.long)
        tt_user_vecs = encode_user_fn(all_u_idx, user_features_t).cpu().numpy().astype(
            np.float32
        )
    tt_scores = tt_user_vecs @ item_embeddings.T
    tt_metrics = compute_ranking_metrics(tt_scores, bundle.test_df, bundle.val_seen, k=k)

    def _tt_single_user_query(u: int) -> list[int]:
        with torch.no_grad():
            u_id = torch.tensor([u], dtype=torch.long)
            u_vec = encode_user_fn(u_id, user_features_t[u_id]).cpu().numpy()
        seen = bundle.val_seen.get(u, set())
        fetch_k = min(num_items, k + len(seen))
        _, indices = faiss_index.search(np.ascontiguousarray(u_vec, dtype=np.float32), fetch_k)
        out: list[int] = []
        for idx in indices[0]:
            ii = int(idx)
            if ii >= 0 and ii not in seen:
                out.append(ii)
                if len(out) >= k:
                    break
        return out

    tt_p50, tt_p95 = _measure_single_user_latency(_tt_single_user_query, test_users)
    meta = json.loads((cfg.artifacts_dir / "metadata.json").read_text(encoding="utf-8"))
    results.append(
        {
            "model": f"PyTorch Two-Tower ({export_fmt} + FAISS, d={cfg.embed_dim})",
            "type": "two_tower_faiss",
            "export_format": export_fmt,
            "train_seconds": meta.get("train_seconds"),
            "best_epoch": meta.get("best_epoch"),
            "recall_at_10": round(tt_metrics[f"recall_at_{k}"], 4),
            "ndcg_at_10": round(tt_metrics[f"ndcg_at_{k}"], 4),
            "hit_rate_at_10": round(tt_metrics[f"hit_rate_at_{k}"], 4),
            "mrr_at_10": round(tt_metrics[f"mrr_at_{k}"], 4),
            "catalog_coverage_at_10": round(tt_metrics[f"catalog_coverage_at_{k}"], 4),
            "p50_latency_ms": tt_p50,
            "p95_latency_ms": tt_p95,
        }
    )

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "MovieLens 100K",
            "split": "chronological_per_user_leave_last_out",
            "positive_rating_threshold": cfg.positive_rating_threshold,
            "num_users": num_users,
            "num_items": num_items,
            "train_interactions": int(len(bundle.train_df)),
            "val_interactions": int(len(bundle.val_df)),
            "test_interactions": int(len(bundle.test_df)),
            "test_users_evaluated": len(test_users),
        },
        "top_k": k,
        "note": (
            "With 1 held-out positive test item per user (leave-last-out), "
            "Recall@10 mathematically equals HitRate@10. All train+val seen items are masked."
        ),
        "models": results,
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.reports_dir / "benchmark_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Benchmark Results (MovieLens 100K, Leave-Last-Out Test Split) ===")
    print(
        f"{'Model':<54} {'Recall@10':>9} {'NDCG@10':>9} {'HitRate@10':>10} "
        f"{'Coverage':>9} {'p95 (ms)':>9}"
    )
    print("-" * 105)
    for row in results:
        print(
            f"{row['model']:<54} "
            f"{row['recall_at_10']:>9.4f} "
            f"{row['ndcg_at_10']:>9.4f} "
            f"{row['hit_rate_at_10']:>10.4f} "
            f"{row['catalog_coverage_at_10']:>9.4f} "
            f"{row['p95_latency_ms']:>9.3f}"
        )
    print(f"\nSaved benchmark report: {out_path}")
    return payload


def main() -> int:
    run_benchmark(load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
