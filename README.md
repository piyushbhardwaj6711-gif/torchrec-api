# torchrec-api

**100% Local PyTorch Two-Tower Neural Recommender & Top-K Retrieval Service** trained from scratch on the real **MovieLens 100K** dataset.

> Zero LLMs. Zero Ollama. Zero external API keys. Zero HuggingFace/Transformer downloads. Trains on CPU, exports an ahead-of-time PyTorch graph (`torch.export` `.pt2` on PyTorch 2.16+ with TorchScript `.pt` fallback for PyTorch `<2.16`), indexes item embeddings in local **FAISS (`IndexFlatIP`)**, and serves sub-3ms p95 personalized Top-K recommendations via **FastAPI + SQLite**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Indexing"]
        ML["MovieLens 100K\n(100,000 real ratings)"] --> Split["dataset.py\nChronological Leave-Last-Out\n(train / val / test)"]
        Split --> Train["train.py\nPyTorch Two-Tower\nInfoNCE + log-Q + AdamW"]
        Train --> Export["Exported Model\ntwo_tower.pt2 + user_tower.pt2\n(0.00e+00 reload parity)"]
        Train --> ItemEmb["Precomputed Item Embeddings\nL2-normalized [1682, 64]"]
        ItemEmb --> FAISS[("FAISS IndexFlatIP\nitems.faiss")]
        Train --> Bench["benchmark.py\nPopularity vs SVD vs Two-Tower"]
    end

    subgraph Online["Online Serving (FastAPI)"]
        Req["Client Request"] --> Rec["GET /recommend/{user_id}"]
        Req --> Sim["GET /similar-items/{item_id}"]
        Req --> Int["POST /interact"]
        Rec --> Enc["User Tower Forward\n(known users)"]
        Enc --> FAISS
        Rec -.->|"Unseen user"| Cold["Popularity / Genre\nCold-Start Fallback"]
        Sim --> FAISS
        Int --> DB[("SQLite (SQLAlchemy 2.0)\nUserInteraction & RecommendationLog")]
        DB -->|"Seen-item filter"| Rec
    end
```

### Engineering Highlights
- **Leak-free evaluation (`src/dataset.py`):** Each user's positive interactions (`rating >= 4.0`) are sorted chronologically by `(timestamp, item_id)` into `train` (`53,491`), `val` (`942`, second-to-last), and `test` (`942`, last). Feature scalers (user `age`, item `release_year`) and popularity counts are fit strictly on training data. `train_seen` masks only interactions with `timestamp <= user_max_train_ts`.
- **Two-Tower Neural Architecture (`src/model.py`):** Separate User Tower (`nn.Embedding` + standardized age + one-hot gender & occupation + MLP) and Item Tower (`nn.Embedding` + 19-dim multi-hot genres + standardized release year + MLP), both outputting L2-normalized `64`-dim vectors.
- **Popularity-debiased contrastive training (`src/train.py`):** `InfoNCE` in-batch contrastive loss + duplicate-positive masking + explicit random negative sampling + `log-Q` popularity bias correction (`log_q_weight=0.8`, `temperature=0.10`), `AdamW`, `CosineAnnealingLR`, gradient clipping (`1.0`), and early stopping on validation `NDCG@10`.
- **AOT Export Compatibility:** PyTorch `2.16.0+cpu` removed `torch.jit.script`; `src/model.py` exports official `torch.export` `.pt2` artifacts (`two_tower.pt2` + `user_tower.pt2` with dynamic batch dimensions and verified `0.00e+00` numerical diff on reload) while retaining TorchScript `.pt` support automatically on PyTorch `<2.16`.
- **Online serving (`src/service.py`, `src/api.py`, `src/db.py`):** Filters both training-seen items and live interactions posted via `POST /interact` immediately; handles cold-start users cleanly via popularity or genre-conditioned fallback (`?genres=Sci-Fi`).

---

## Benchmark Results (MovieLens 100K)

All metrics below come verbatim from [`reports/benchmark_results.json`](reports/benchmark_results.json) (`timestamp_utc: 2026-12-27T20:38:17.649887+00:00`) evaluated on the exact same held-out **chronological per-user leave-last-out test split** (`942` users, `1,682` catalog items, all `train + val` seen items masked).

| Model | Recall@10 | NDCG@10 | HitRate@10 | MRR@10 | Catalog Coverage@10 | p50 Latency (ms) | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Popularity | 0.0679 | 0.0349 | 0.0679 | 0.0249 | 0.0571 | 0.033 | 0.091 |
| TruncatedSVD (rank=64) | 0.1115 | 0.0589 | 0.1115 | 0.0434 | 0.3074 | 0.059 | 0.109 |
| **PyTorch Two-Tower (`torch_export` + FAISS, d=64)** | **0.1295** | **0.0661** | **0.1295** | **0.0470** | **0.5178** | **1.185** | **2.010** |

> **Metric note:** With 1 held-out positive test item per user (leave-last-out), `Recall@10` mathematically equals `HitRate@10`.

### Key Takeaways
- **+90.7% relative Recall@10** and **+89.4% relative NDCG@10** over Global Popularity (`0.0679 -> 0.1295`, `0.0349 -> 0.0661`).
- **+16.1% relative Recall@10** and **+12.2% relative NDCG@10** over `TruncatedSVD (rank=64)` (`0.1115 -> 0.1295`, `0.0589 -> 0.0661`).
- **9.1x higher catalog coverage** than Popularity (`51.8%` vs `5.7%`, and `+68.4%` over SVD's `30.7%`), driven by `log-Q` popularity correction.
- **2.010 ms p95** single-user inference latency (`user_tower` forward + `FAISS IndexFlatIP` search + seen-item filtering) on CPU.
- Early stopped at epoch `14` (best epoch `9`, `val_NDCG@10 = 0.0823`, training time `97.26s` while sharing CPU with pytest; standalone runs are faster; export parity diff = `0.00e+00`). Training curve is saved in [`reports/training_curve.json`](reports/training_curve.json).

---

## Quickstart (100% Local)

### 1. Create environment & install CPU dependencies
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Download & verify MovieLens 100K
```bash
python data/fetch_movielens.py
# Verifies: u.data (100,000), u.user (943), u.item (1,682), u.genre (19)
```

### 3. Train Two-Tower model & export artifacts + FAISS index
```bash
python -m src.train
```

### 4. Run 3-way benchmark (updates `reports/benchmark_results.json`)
```bash
python -m src.benchmark
```

### 5. Start the FastAPI server & interactive Web UI
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
- **Interactive UI (`torchrec Studio`):** `http://127.0.0.1:8000/` (For You, Similar Movies autocomplete, Cold-Start Lab, live Benchmark & Training Curve SVG charts, SQLite Activity Trail — 100% local, zero npm/CDNs)
- **Swagger OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 6. Lint, test, and Docker
```bash
ruff check src data tests
pytest -v

docker build -t torchrec-api:local .
docker run --rm -p 8000:8000 torchrec-api:local
curl http://127.0.0.1:8000/health
```

---

## API Reference

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | `GET` | Model loaded, FAISS readiness, DB connectivity, catalog & interaction counts |
| `/recommend/{user_id}?k=10` | `GET` | Personalized Top-K recommendations (filters seen items; optional `&genres=Action,Sci-Fi` for cold-start fallback) |
| `/interact` | `POST` | Persists a user-item event (`click`/`view`/`like`/`rating`) in SQLite and immediately excludes it from future recs |
| `/similar-items/{item_id}?k=10` | `GET` | Item-to-item nearest-neighbor search over learned item tower embeddings in FAISS |

### Example Calls
```bash
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/recommend/1?k=5"
curl "http://127.0.0.1:8000/recommend/99999?k=5&genres=Sci-Fi"
curl "http://127.0.0.1:8000/similar-items/50?k=5"
curl -X POST http://127.0.0.1:8000/interact \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "item_id": 50, "event_type": "like", "rating": 5.0}'
```

---

## Repository Structure

```text
torchrec-api/
├── README.md
├── pyproject.toml
├── requirements.txt
├── Dockerfile
├── .github/workflows/ci.yml
├── data/
│   └── fetch_movielens.py
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── benchmark.py
│   ├── db.py
│   ├── schemas.py
│   ├── service.py
│   └── api.py
├── reports/
│   ├── benchmark_results.json
│   └── training_curve.json
└── tests/
    ├── test_dataset.py
    ├── test_model.py
    └── test_api.py
```

---

## Limitations & Next Steps
- **Online model updates:** `POST /interact` updates SQLite and seen-item filtering immediately; folding new interactions into user embeddings requires periodic retraining or adding a lightweight streaming user-history encoder (e.g., pooled recent item vectors).
- **Two-stage ranking:** Pairing Two-Tower FAISS candidate generation (Top-100) with a pointwise gradient-boosted or MLP cross-feature reranker is the natural production next step.
