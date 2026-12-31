"""Integration tests for FastAPI endpoints using a tiny local MovieLens fixture."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from src.api import create_app
from src.config import Config
from src.db import RecommendationLog
from src.train import train


def _write_fixture_and_train(tmp_path: Path) -> Config:
    data_dir = tmp_path / "ml-100k"
    data_dir.mkdir(parents=True, exist_ok=True)
    genres = ["unknown", "Action", "Comedy", "Drama", "Sci-Fi"]
    (data_dir / "u.genre").write_text(
        "\n".join(f"{g}|{i}" for i, g in enumerate(genres)) + "\n",
        encoding="latin-1",
    )
    users = [f"{u}|{20 + u}|{'M' if u % 2 else 'F'}|engineer|1000{u}" for u in range(1, 9)]
    (data_dir / "u.user").write_text("\n".join(users) + "\n", encoding="latin-1")

    items = [
        "1|Space Wars (1995)|01-Jan-1995||http://x|0|1|0|0|1",
        "2|Star Quest (1996)|01-Jan-1996||http://x|0|1|0|0|1",
        "3|Laugh Track (1994)|01-Jan-1994||http://x|0|0|1|0|0",
        "4|Funny Days (1997)|01-Jan-1997||http://x|0|0|1|0|0",
        "5|Deep Drama (1993)|01-Jan-1993||http://x|0|0|0|1|0",
        "6|Quiet River (1998)|01-Jan-1998||http://x|0|0|0|1|0",
        "7|Laser Run (1999)|01-Jan-1999||http://x|0|1|0|0|1",
        "8|Night City (1992)|01-Jan-1992||http://x|0|1|0|1|0",
        "9|Cosmic Joke (1995)|01-Jan-1995||http://x|0|0|1|0|1",
        "10|Final Act (1996)|01-Jan-1996||http://x|0|0|0|1|0",
        "11|Galaxy Drift (1997)|01-Jan-1997||http://x|0|1|0|0|1",
        "12|Stage Play (1991)|01-Jan-1991||http://x|0|0|0|1|0",
    ]
    (data_dir / "u.item").write_text("\n".join(items) + "\n", encoding="latin-1")

    rows: list[str] = []
    for u in range(1, 9):
        base = [1, 2, 3, 4, 5] if u <= 4 else [5, 6, 7, 8, 9]
        for step, iid in enumerate(base, start=1):
            rows.append(f"{u}\t{iid}\t5\t{1000 + step * 10 + u}")
    (data_dir / "u.data").write_text("\n".join(rows) + "\n", encoding="latin-1")

    cfg = Config(
        data_dir=data_dir,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        embed_dim=16,
        hidden_dim=24,
        batch_size=16,
        epochs=2,
        early_stop_patience=2,
        top_k=5,
        seed=42,
    )
    train(cfg)
    return cfg


def test_all_endpoints_end_to_end(tmp_path: Path) -> None:
    cfg = _write_fixture_and_train(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # 1. GET /health
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["model_loaded"] is True
        assert hdata["faiss_index_ready"] is True
        assert hdata["db_ok"] is True
        assert hdata["num_users"] == 8
        assert hdata["num_items"] == 12

        # 2. GET /recommend/{user_id} filters training-seen items (user 1 saw items 1,2,3 in train)
        rec = client.get("/recommend/1?k=5")
        assert rec.status_code == 200
        rdata = rec.json()
        assert rdata["strategy"] == "two_tower_faiss"
        assert rdata["cold_start"] is False
        assert len(rdata["items"]) == 5
        rec_ids = [item["item_id"] for item in rdata["items"]]
        assert not ({1, 2, 3} & set(rec_ids))

        # 3. POST /interact updates seen-item filtering immediately
        newly_seen = rec_ids[0]
        inter = client.post(
            "/interact",
            json={"user_id": 1, "item_id": newly_seen, "event_type": "like", "rating": 5.0},
        )
        assert inter.status_code == 201
        assert inter.json()["item_id"] == newly_seen

        rec_after = client.get("/recommend/1?k=5")
        assert rec_after.status_code == 200
        rec_ids_after = [item["item_id"] for item in rec_after.json()["items"]]
        assert newly_seen not in rec_ids_after

        # Invalid item_id -> 404
        assert (
            client.post(
                "/interact",
                json={"user_id": 1, "item_id": 9999, "event_type": "click"},
            ).status_code
            == 404
        )

        # 4. Cold-start user fallback (popularity and genre-conditioned)
        cold = client.get("/recommend/9999?k=4")
        assert cold.status_code == 200
        assert cold.json()["cold_start"] is True
        assert cold.json()["strategy"] == "popularity_cold_start"
        assert len(cold.json()["items"]) == 4

        cold_genre = client.get("/recommend/9999?k=3&genres=Action")
        assert cold_genre.status_code == 200
        assert cold_genre.json()["cold_start"] is True
        assert cold_genre.json()["strategy"] == "genre_cold_start"
        assert "Action" in cold_genre.json()["items"][0]["genres"]

        # 5. GET /similar-items/{item_id}
        sim = client.get("/similar-items/1?k=4")
        assert sim.status_code == 200
        sdata = sim.json()
        assert sdata["query_item_id"] == 1
        assert len(sdata["items"]) == 4
        assert all(item["item_id"] != 1 for item in sdata["items"])

        assert client.get("/similar-items/9999?k=4").status_code == 404

        # 6. Verify RecommendationLog persisted in SQLite
        with client.app.state.db.SessionLocal() as session:
            logs = session.scalars(select(RecommendationLog)).all()
            assert len(logs) == 4

        # 7. Verify interactive web UI & helper endpoints
        ui_res = client.get("/")
        assert ui_res.status_code == 200
        assert "torchrec" in ui_res.text

        css_res = client.get("/static/styles.css")
        assert css_res.status_code == 200

        js_res = client.get("/static/app.js")
        assert js_res.status_code == 200

        meta_res = client.get("/catalog/meta")
        assert meta_res.status_code == 200
        mdata = meta_res.json()
        assert mdata["total_users"] == 8
        assert mdata["total_items"] == 12
        assert "Action" in mdata["genre_names"]

        search_res = client.get("/items/search?q=Space")
        assert search_res.status_code == 200
        assert search_res.json()["items"][0]["title"] == "Space Wars (1995)"

        profile_res = client.get("/users/1")
        assert profile_res.status_code == 200
        assert profile_res.json()["known"] is True
        assert profile_res.json()["seen_count"] >= 3

        rep_res = client.get("/reports")
        assert rep_res.status_code == 200
        assert "benchmark" in rep_res.json()
        assert "training_curve" in rep_res.json()

        act_res = client.get("/activity")
        assert act_res.status_code == 200
        assert len(act_res.json()["interactions"]) == 1
        assert len(act_res.json()["recommendations"]) == 4
