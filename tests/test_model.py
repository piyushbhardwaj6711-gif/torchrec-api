"""Tests for Two-Tower shapes, L2 normalization, InfoNCE loss, and TorchScript parity."""

from __future__ import annotations

from pathlib import Path

import torch

from src.model import (
    TwoTowerModel,
    export_two_tower,
    info_nce_loss,
    load_exported_two_tower,
)


def test_forward_shapes_and_unit_l2_norm() -> None:
    torch.manual_seed(42)
    model = TwoTowerModel(
        num_users=20,
        user_feat_dim=6,
        num_items=30,
        item_feat_dim=8,
        embed_dim=16,
        hidden_dim=32,
        dropout=0.0,
    )
    model.eval()
    u_idx = torch.tensor([0, 3, 7, 19], dtype=torch.long)
    u_feats = torch.randn(4, 6)
    i_idx = torch.tensor([1, 5, 11, 29], dtype=torch.long)
    i_feats = torch.randn(4, 8)

    u_vec, i_vec = model(u_idx, u_feats, i_idx, i_feats)
    assert u_vec.shape == (4, 16)
    assert i_vec.shape == (4, 16)
    assert torch.allclose(u_vec.norm(p=2, dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(i_vec.norm(p=2, dim=-1), torch.ones(4), atol=1e-5)


def test_info_nce_loss_masks_duplicates_and_backprops() -> None:
    torch.manual_seed(0)
    model = TwoTowerModel(
        num_users=10,
        user_feat_dim=4,
        num_items=12,
        item_feat_dim=5,
        embed_dim=16,
        hidden_dim=24,
        dropout=0.0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    u_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    u_feats = torch.randn(4, 4)
    # Intentionally duplicate item index 2 in batch to test false-negative masking.
    pos_idx = torch.tensor([2, 5, 2, 9], dtype=torch.long)
    pos_feats = torch.randn(4, 5)
    neg_idx = torch.tensor([0, 1, 3, 4], dtype=torch.long)
    neg_feats = torch.randn(4, 5)
    log_q = torch.full((12,), 1.0 / 12.0)

    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        u_vec, p_vec = model(u_idx, u_feats, pos_idx, pos_feats)
        n_vec = model.encode_item(neg_idx, neg_feats)
        loss = info_nce_loss(
            u_vec,
            p_vec,
            pos_idx,
            neg_item_vecs=n_vec,
            log_q_probs=log_q,
            log_q_weight=0.8,
            temperature=0.1,
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]


def test_export_reload_parity(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = TwoTowerModel(
        num_users=10,
        user_feat_dim=4,
        num_items=15,
        item_feat_dim=6,
        embed_dim=16,
        hidden_dim=24,
        dropout=0.1,
    )
    model.eval()
    export_format, artifact_path = export_two_tower(model, 4, 6, tmp_path)
    assert artifact_path.exists()
    assert export_format in {"torchscript", "torch_export"}

    reloaded_full, reloaded_user, loaded_fmt = load_exported_two_tower(tmp_path)
    assert loaded_fmt == export_format

    u_idx = torch.tensor([0, 2, 9], dtype=torch.long)
    u_feats = torch.randn(3, 4)
    i_idx = torch.tensor([1, 4, 14], dtype=torch.long)
    i_feats = torch.randn(3, 6)

    with torch.no_grad():
        ref_u, ref_i = model(u_idx, u_feats, i_idx, i_feats)
        got_u, got_i = reloaded_full(u_idx, u_feats, i_idx, i_feats)
        enc_u = reloaded_user(u_idx, u_feats)

    assert torch.allclose(ref_u, got_u, atol=1e-5)
    assert torch.allclose(ref_i, got_i, atol=1e-5)
    assert torch.allclose(ref_u, enc_u, atol=1e-5)
