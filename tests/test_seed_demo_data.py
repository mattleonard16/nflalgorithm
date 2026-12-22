"""`make demo` is what a new user runs first, so it must work on the current schema."""

from __future__ import annotations

import pytest

from config import config
from schema_migrations import MigrationManager
from scripts import seed_demo_data
from utils.db import execute, fetchone


@pytest.fixture()
def demo_db(tmp_path, monkeypatch) -> str:
    path = str(tmp_path / "demo.db")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", path)
    monkeypatch.setattr(config.database, "backend", "sqlite")
    monkeypatch.setattr(config.database, "path", path)
    return path


def _count(table: str, where: str = "1 = 1") -> int:
    return fetchone(f"SELECT COUNT(*) FROM {table} WHERE {where}")[0]


def test_the_demo_fills_every_page(demo_db, monkeypatch):
    from fastapi.testclient import TestClient

    from api.application import app
    from tests.conftest import clear_nba_cache

    monkeypatch.setattr(seed_demo_data, "UPCOMING_WEEK", 3)
    monkeypatch.setattr(seed_demo_data, "NBA_GRADED_DAYS", 2)
    monkeypatch.setattr(config.api, "demo_mode", True)
    seed_demo_data.main([])
    clear_nba_cache()

    client = TestClient(app)
    weeks = client.get("/api/meta").json()["weeks"]
    assert [row["week"] for row in weeks] == [3, 2, 1]
    season = weeks[0]["season"]
    card = client.get("/api/value-bets", params={"season": season, "week": 3}).json()
    assert card["total"] > 0
    assert card["model_version"] == seed_demo_data.DEMO_VERSION
    slate = client.get("/api/projections", params={"season": season, "week": 3}).json()
    assert slate["total_count"] > 0
    assert client.get("/api/performance").json()["total_bets"] > 0
    for sport in ("nfl", "nba"):
        backtest = client.get("/api/backtest/summary", params={"sport": sport}).json()
        assert backtest["summary"]["total_bets"] > 0, sport
    assert client.get("/api/nba/value-bets").json()["bets"]

    assert _count("agent_decisions") > 0
    assert _count("clv_weekly", "clv_bp <> 0") > 0


def test_the_demo_refuses_a_database_with_real_rows(demo_db):
    MigrationManager(demo_db).run()
    execute(
        "INSERT INTO player_stats_enhanced (player_id, season, week, name, team, position) "
        "VALUES ('KC_real_player', 2025, 1, 'Real Player', 'KC', 'WR')"
    )

    with pytest.raises(SystemExit, match="nothing was written"):
        seed_demo_data.main([])

    assert _count("player_stats_enhanced") == 1
    assert _count("weekly_projections") == 0
