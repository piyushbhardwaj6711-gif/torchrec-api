"""PyTorch Two-Tower neural retrieval architecture with L2-normalized embeddings."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    """Encodes (user_idx, user_metadata_features) into an L2-normalized vector."""

    def __init__(
        self,
        num_users: int,
        user_feat_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.05)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim + user_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, user_idx: torch.Tensor, user_feats: torch.Tensor) -> torch.Tensor:
        emb = self.user_embedding(user_idx)
        combined = torch.cat([emb, user_feats], dim=-1)
        out = self.mlp(combined)
        return F.normalize(out, p=2, dim=-1)


class ItemTower(nn.Module):
    """Encodes (item_idx, item_metadata_features) into an L2-normalized vector."""

    def __init__(
        self,
        num_items: int,
        item_feat_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.05)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim + item_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, item_idx: torch.Tensor, item_feats: torch.Tensor) -> torch.Tensor:
        emb = self.item_embedding(item_idx)
        combined = torch.cat([emb, item_feats], dim=-1)
        out = self.mlp(combined)
        return F.normalize(out, p=2, dim=-1)


class TwoTowerModel(nn.Module):
    """Two-Tower retrieval model compatible with TorchScript export."""

    def __init__(
        self,
        num_users: int,
        user_feat_dim: int,
        num_items: int,
        item_feat_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.user_tower = UserTower(
            num_users=num_users,
            user_feat_dim=user_feat_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.item_tower = ItemTower(
            num_items=num_items,
            item_feat_dim=item_feat_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    @torch.jit.export
    def encode_user(self, user_idx: torch.Tensor, user_feats: torch.Tensor) -> torch.Tensor:
        """Encode user batch to unit-norm embedding [B, embed_dim]."""
        return self.user_tower(user_idx, user_feats)

    @torch.jit.export
    def encode_item(self, item_idx: torch.Tensor, item_feats: torch.Tensor) -> torch.Tensor:
        """Encode item batch to unit-norm embedding [B, embed_dim]."""
        return self.item_tower(item_idx, item_feats)

    def forward(
        self,
        user_idx: torch.Tensor,
        user_feats: torch.Tensor,
        item_idx: torch.Tensor,
        item_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (user_embeddings, item_embeddings), both L2-normalized."""
        return self.encode_user(user_idx, user_feats), self.encode_item(item_idx, item_feats)


def info_nce_loss(
    user_vecs: torch.Tensor,
    pos_item_vecs: torch.Tensor,
    pos_item_indices: torch.Tensor,
    *,
    neg_item_vecs: torch.Tensor | None = None,
    log_q_probs: torch.Tensor | None = None,
    log_q_weight: float = 0.0,
    temperature: float = 0.10,
) -> torch.Tensor:
    """In-batch InfoNCE loss with duplicate-item masking and optional log-Q correction.

    When `neg_item_vecs` is supplied, explicit random negatives are appended to the
    candidate matrix for hybrid in-batch + random negative sampling.
    """
    batch_size = user_vecs.shape[0]
    logits = (user_vecs @ pos_item_vecs.T) / temperature  # [B, B]

    if log_q_probs is not None and log_q_weight > 0.0:
        batch_log_q = torch.log(log_q_probs[pos_item_indices].clamp_min(1e-12))
        logits = logits - log_q_weight * batch_log_q.unsqueeze(0)

    # Mask accidental duplicate positives appearing in other rows of the same batch.
    same_item = pos_item_indices.unsqueeze(0) == pos_item_indices.unsqueeze(1)
    diag = torch.eye(batch_size, dtype=torch.bool, device=user_vecs.device)
    false_neg_mask = same_item & ~diag
    logits = logits.masked_fill(false_neg_mask, -1e9)

    if neg_item_vecs is not None:
        explicit_neg_logits = (user_vecs * neg_item_vecs).sum(dim=-1, keepdim=True) / temperature
        logits = torch.cat([logits, explicit_neg_logits], dim=1)

    labels = torch.arange(batch_size, dtype=torch.long, device=user_vecs.device)
    return F.cross_entropy(logits, labels)


def export_two_tower(
    model: TwoTowerModel,
    user_feats_dim: int,
    item_feats_dim: int,
    artifacts_dir: Path,
) -> tuple[str, Path]:
    """Export TwoTowerModel as TorchScript (PyTorch <2.16) or torch.export (PyTorch 2.16+)."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if hasattr(torch.jit, "script"):
        ts_path = artifacts_dir / "two_tower.pt"
        scripted = torch.jit.script(model)
        scripted.save(str(ts_path))
        return "torchscript", ts_path

    # PyTorch 2.16+ removed torch.jit.script; use official torch.export .pt2 AOT format.
    pt2_path = artifacts_dir / "two_tower.pt2"
    sample_u = torch.tensor([0, 1], dtype=torch.long)
    sample_uf = torch.zeros((2, user_feats_dim), dtype=torch.float32)
    sample_i = torch.tensor([0, 1], dtype=torch.long)
    sample_if = torch.zeros((2, item_feats_dim), dtype=torch.float32)

    batch_dim = torch.export.Dim("batch", min=1, max=100_000)
    ep_full = torch.export.export(
        model,
        (sample_u, sample_uf, sample_i, sample_if),
        dynamic_shapes={
            "user_idx": {0: batch_dim},
            "user_feats": {0: batch_dim},
            "item_idx": {0: batch_dim},
            "item_feats": {0: batch_dim},
        },
    )
    torch.export.save(ep_full, pt2_path)

    ep_user = torch.export.export(
        model.user_tower,
        (sample_u, sample_uf),
        dynamic_shapes={
            "user_idx": {0: batch_dim},
            "user_feats": {0: batch_dim},
        },
    )
    torch.export.save(ep_user, artifacts_dir / "user_tower.pt2")
    return "torch_export", pt2_path


def load_exported_two_tower(
    artifacts_dir: Path,
) -> tuple[Callable[..., tuple[torch.Tensor, torch.Tensor]], Callable[..., torch.Tensor], str]:
    """Load exported TwoTowerModel returning (forward_fn, encode_user_fn, format_name)."""
    pt2_path = artifacts_dir / "two_tower.pt2"
    ts_path = artifacts_dir / "two_tower.pt"
    user_pt2 = artifacts_dir / "user_tower.pt2"

    if pt2_path.exists() and user_pt2.exists():
        ep_full = torch.export.load(pt2_path)
        ep_user = torch.export.load(user_pt2)
        return ep_full.module(), ep_user.module(), "torch_export"

    if ts_path.exists() and hasattr(torch.jit, "load"):
        loaded = torch.jit.load(str(ts_path), map_location="cpu")
        loaded.eval()
        return loaded, loaded.encode_user, "torchscript"

    target = pt2_path if pt2_path.exists() else ts_path
    ep_full = torch.export.load(target)
    full_mod = ep_full.module()

    def _encode_user_only(u_idx: torch.Tensor, u_feats: torch.Tensor) -> torch.Tensor:
        dummy_i = torch.zeros_like(u_idx)
        dummy_if = torch.zeros((u_idx.shape[0], 1), dtype=u_feats.dtype, device=u_feats.device)
        return full_mod(u_idx, u_feats, dummy_i, dummy_if)[0]

    return full_mod, _encode_user_only, "torch_export"
