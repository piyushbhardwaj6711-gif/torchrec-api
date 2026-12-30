"""Central configuration and hyperparameters for torchrec-api."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """Paths and reproducible training hyperparameters."""

    data_dir: Path = ROOT_DIR / "data" / "ml-100k"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    reports_dir: Path = ROOT_DIR / "reports"
    database_url: str = f"sqlite:///{(ROOT_DIR / 'torchrec.db').as_posix()}"

    # Dataset split
    positive_rating_threshold: float = 4.0
    min_user_positives_for_split: int = 3

    # Model architecture & training
    embed_dim: int = 64
    hidden_dim: int = 128
    dropout: float = 0.15
    batch_size: int = 512
    epochs: int = 18
    early_stop_patience: int = 5
    lr: float = 2e-3
    weight_decay: float = 1e-4
    temperature: float = 0.10
    log_q_weight: float = 0.8
    grad_clip_norm: float = 1.0
    seed: int = 42

    # Evaluation / serving
    top_k: int = 10
    svd_components: int = 64


def load_config() -> Config:
    """Build runtime config allowing environment variable overrides."""
    return Config(
        data_dir=Path(os.getenv("MOVIELENS_DIR", str(ROOT_DIR / "data" / "ml-100k"))),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts"))),
        reports_dir=Path(os.getenv("REPORTS_DIR", str(ROOT_DIR / "reports"))),
        database_url=os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(ROOT_DIR / 'torchrec.db').as_posix()}",
        ),
        top_k=int(os.getenv("TOP_K", "10")),
    )
