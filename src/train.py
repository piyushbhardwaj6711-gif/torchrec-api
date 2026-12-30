"""Reproducible CPU training loop, TorchScript export, and FAISS index builder."""

from __future__ import annotations

import json
import random
import time
from typing import Any

import faiss
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import Config, load_config
from src.dataset import (
    ImplicitInteractionDataset,
    MovieLensBundle,
    compute_ranking_metrics,
    prepare_movielens_bundle,
)
from src.model import TwoTowerModel, export_two_tower, info_nce_loss, load_exported_two_tower


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def compute_all_embeddings(
    model: TwoTowerModel,
    user_features_t: torch.Tensor,
    item_features_t: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode every user and item into L2-normalized float32 NumPy arrays."""
    model.eval()
    user_ids = torch.arange(user_features_t.shape[0], dtype=torch.long)
    item_ids = torch.arange(item_features_t.shape[0], dtype=torch.long)
    user_vecs = model.encode_user(user_ids, user_features_t).cpu().numpy().astype(np.float32)
    item_vecs = model.encode_item(item_ids, item_features_t).cpu().numpy().astype(np.float32)
    return user_vecs, item_vecs


def build_and_save_artifacts(
    model: TwoTowerModel,
    bundle: MovieLensBundle,
    cfg: Config,
    history: list[dict[str, float]],
    best_epoch: int,
    best_val_ndcg: float,
    train_seconds: float,
) -> dict[str, Any]:
    """Persist PyTorch checkpoint, TorchScript model, FAISS index, and serving metadata."""
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    user_feats_t = torch.from_numpy(bundle.user_features)
    item_feats_t = torch.from_numpy(bundle.item_features)
    model.eval()

    # 1. Save raw state dict + architecture hyperparameters
    state_path = cfg.artifacts_dir / "two_tower_state.pt"
    arch_config = {
        "num_users": bundle.num_users,
        "user_feat_dim": int(bundle.user_features.shape[1]),
        "num_items": bundle.num_items,
        "item_feat_dim": int(bundle.item_features.shape[1]),
        "embed_dim": cfg.embed_dim,
        "hidden_dim": cfg.hidden_dim,
        "dropout": cfg.dropout,
    }
    torch.save({"state_dict": model.state_dict(), "arch": arch_config}, state_path)

    # 2. Export TorchScript (PyTorch <2.16) or torch.export AOT graph (PyTorch 2.16+) & verify
    export_format, ts_path = export_two_tower(
        model,
        user_feats_dim=int(bundle.user_features.shape[1]),
        item_feats_dim=int(bundle.item_features.shape[1]),
        artifacts_dir=cfg.artifacts_dir,
    )

    reloaded_full, reloaded_user, _ = load_exported_two_tower(cfg.artifacts_dir)
    with torch.no_grad():
        sample_u = torch.arange(min(8, bundle.num_users), dtype=torch.long)
        sample_i = torch.arange(min(8, bundle.num_items), dtype=torch.long)
        ref_u, ref_i = model(sample_u, user_feats_t[sample_u], sample_i, item_feats_t[sample_i])
        got_u, got_i = reloaded_full(
            sample_u, user_feats_t[sample_u], sample_i, item_feats_t[sample_i]
        )
        got_u_only = reloaded_user(sample_u, user_feats_t[sample_u])
        max_parity_diff = float(
            max(
                (ref_u - got_u).abs().max().item(),
                (ref_i - got_i).abs().max().item(),
                (ref_u - got_u_only).abs().max().item(),
            )
        )
    if max_parity_diff > 1e-5:
        raise RuntimeError(
            f"Export parity check failed ({export_format}): max_diff={max_parity_diff}"
        )

    # 3. Precompute L2-normalized item embeddings and build FAISS IndexFlatIP
    _, item_embeddings = compute_all_embeddings(model, user_feats_t, item_feats_t)
    item_emb_path = cfg.artifacts_dir / "item_embeddings.npy"
    np.save(item_emb_path, np.ascontiguousarray(item_embeddings, dtype=np.float32))

    index = faiss.IndexFlatIP(item_embeddings.shape[1])
    index.add(np.ascontiguousarray(item_embeddings, dtype=np.float32))
    faiss_path = cfg.artifacts_dir / "items.faiss"
    faiss.write_index(index, str(faiss_path))

    # 4. Persist preprocessed feature arrays and serving metadata
    np.save(cfg.artifacts_dir / "user_features.npy", bundle.user_features)
    np.save(cfg.artifacts_dir / "item_features.npy", bundle.item_features)
    np.save(cfg.artifacts_dir / "item_train_counts.npy", bundle.item_train_counts)

    popular_item_indices = np.argsort(-bundle.item_train_counts).tolist()
    metadata = {
        "arch": arch_config,
        "user2idx": {str(k): v for k, v in bundle.user2idx.items()},
        "idx2user": bundle.idx2user,
        "item2idx": {str(k): v for k, v in bundle.item2idx.items()},
        "idx2item": bundle.idx2item,
        "genre_names": bundle.genre_names,
        "item_catalog": bundle.item_catalog,
        "popular_item_indices": [int(i) for i in popular_item_indices],
        "train_seen": {
            str(u): sorted(int(i) for i in items) for u, items in bundle.train_seen.items()
        },
        "train_val_seen": {
            str(u): sorted(int(i) for i in items) for u, items in bundle.val_seen.items()
        },
        "positive_rating_threshold": cfg.positive_rating_threshold,
        "seed": cfg.seed,
        "best_epoch": best_epoch,
        "best_val_ndcg_at_10": round(best_val_ndcg, 6),
        "export_format": export_format,
        "exported_path": ts_path.name,
        "export_max_parity_diff": max_parity_diff,
        "train_seconds": round(train_seconds, 2),
    }
    meta_path = cfg.artifacts_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

    # 5. Save training curve report
    curve_report = {
        "config": {
            "embed_dim": cfg.embed_dim,
            "hidden_dim": cfg.hidden_dim,
            "dropout": cfg.dropout,
            "batch_size": cfg.batch_size,
            "epochs_configured": cfg.epochs,
            "early_stop_patience": cfg.early_stop_patience,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "temperature": cfg.temperature,
            "log_q_weight": cfg.log_q_weight,
            "seed": cfg.seed,
        },
        "dataset": {
            "train_rows": int(len(bundle.train_df)),
            "val_rows": int(len(bundle.val_df)),
            "test_rows": int(len(bundle.test_df)),
            "num_users": bundle.num_users,
            "num_items": bundle.num_items,
            "user_feat_dim": int(bundle.user_features.shape[1]),
            "item_feat_dim": int(bundle.item_features.shape[1]),
        },
        "best_epoch": best_epoch,
        "best_val_ndcg_at_10": round(best_val_ndcg, 6),
        "train_seconds": round(train_seconds, 2),
        "export_format": export_format,
        "export_max_parity_diff": max_parity_diff,
        "history": history,
    }
    curve_path = cfg.reports_dir / "training_curve.json"
    curve_path.write_text(json.dumps(curve_report, indent=2), encoding="utf-8")
    return curve_report


def train(cfg: Config | None = None) -> dict[str, Any]:
    """Train the PyTorch Two-Tower model on CPU and export artifacts."""
    cfg = cfg or load_config()
    set_seed(cfg.seed)

    if not cfg.data_dir.exists():
        raise FileNotFoundError(
            f"MovieLens 100K not found at {cfg.data_dir}. Run `python data/fetch_movielens.py`."
        )

    print(f"Loading MovieLens 100K from {cfg.data_dir}...")
    bundle = prepare_movielens_bundle(
        cfg.data_dir,
        positive_rating_threshold=cfg.positive_rating_threshold,
        min_user_positives=cfg.min_user_positives_for_split,
    )
    print(
        f"Split ready -> train={len(bundle.train_df)}, val={len(bundle.val_df)}, "
        f"test={len(bundle.test_df)} | users={bundle.num_users}, items={bundle.num_items}"
    )

    dataset = ImplicitInteractionDataset(
        bundle.train_df["user_idx"].to_numpy(dtype=np.int64),
        bundle.train_df["item_idx"].to_numpy(dtype=np.int64),
        num_items=bundle.num_items,
        user_positives=bundle.train_pos,
        seed=cfg.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )

    user_feats_t = torch.from_numpy(bundle.user_features)
    item_feats_t = torch.from_numpy(bundle.item_features)
    log_q_probs_t = torch.from_numpy(bundle.item_sampling_probs)

    model = TwoTowerModel(
        num_users=bundle.num_users,
        user_feat_dim=int(bundle.user_features.shape[1]),
        num_items=bundle.num_items,
        item_feat_dim=int(bundle.item_features.shape[1]),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_val_ndcg = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for u_idx, pos_idx, neg_idx in loader:
            optimizer.zero_grad(set_to_none=True)
            u_vecs, pos_vecs = model(
                u_idx,
                user_feats_t[u_idx],
                pos_idx,
                item_feats_t[pos_idx],
            )
            neg_vecs = model.encode_item(neg_idx, item_feats_t[neg_idx])
            loss = info_nce_loss(
                u_vecs,
                pos_vecs,
                pos_idx,
                neg_item_vecs=neg_vecs,
                log_q_probs=log_q_probs_t,
                log_q_weight=cfg.log_q_weight,
                temperature=cfg.temperature,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        user_vecs_np, item_vecs_np = compute_all_embeddings(model, user_feats_t, item_feats_t)
        val_scores = user_vecs_np @ item_vecs_np.T
        val_metrics = compute_ranking_metrics(
            val_scores,
            bundle.val_df,
            bundle.train_seen,
            k=cfg.top_k,
        )
        val_ndcg = val_metrics[f"ndcg_at_{cfg.top_k}"]
        val_recall = val_metrics[f"recall_at_{cfg.top_k}"]
        lr_now = float(scheduler.get_last_lr()[0])

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(avg_loss, 5),
                "val_recall_at_10": round(val_recall, 5),
                "val_ndcg_at_10": round(val_ndcg, 5),
                "lr": round(lr_now, 7),
            }
        )
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | loss={avg_loss:.4f} | "
            f"val_Recall@{cfg.top_k}={val_recall:.4f} | val_NDCG@{cfg.top_k}={val_ndcg:.4f} | "
            f"lr={lr_now:.6f}"
        )

        if val_ndcg > best_val_ndcg:
            best_val_ndcg = val_ndcg
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                print(
                    f"Early stopping at epoch {epoch} (best epoch {best_epoch}, "
                    f"val_NDCG@{cfg.top_k}={best_val_ndcg:.4f})."
                )
                break

    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    report = build_and_save_artifacts(
        model,
        bundle,
        cfg,
        history,
        best_epoch,
        best_val_ndcg,
        train_seconds,
    )
    print(
        f"\nTraining finished in {train_seconds:.2f}s | best_epoch={best_epoch} | "
        f"best_val_NDCG@{cfg.top_k}={best_val_ndcg:.4f} | "
        f"export={report['export_format']} parity_diff={report['export_max_parity_diff']:.2e}",
        flush=True,
    )
    return report


def main() -> int:
    train(load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
