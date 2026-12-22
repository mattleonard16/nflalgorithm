"""Opening/closing line derivation from append-only weekly_odds history.

load_opening_lines picks the chronologically first snapshot and
load_closing_lines the last one at or before kickoff, per
(season, week, player_id, market, sportsbook) key. as_of is parsed as a UTC
timestamp, not compared as text, so mixed offsets order chronologically. Both
screen out snapshots utils.odds_quality says cannot be graded (SimBook,
unjoinable keys), so every fixture uses a canonical game key as event_id.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from config import config
from schema_migrations import MigrationManager
from scripts.backfill_line_accuracy import (
    load_closing_lines,
    load_opening_lines,
    persist_results,
)


@contextmanager
def use_database(db_path: Path):
    original_path = config.database.path
    original_backend = config.database.backend
    env_backend = os.environ.get("DB_BACKEND")
    env_sqlite_path = os.environ.get("SQLITE_DB_PATH")
    os.environ["DB_BACKEND"] = "sqlite"
    os.environ["SQLITE_DB_PATH"] = str(db_path)
    config.database.backend = "sqlite"
    config.database.path = str(db_path)
    try:
        yield
    finally:
        config.database.path = original_path
        config.database.backend = original_backend
        if env_backend is not None:
            os.environ["DB_BACKEND"] = env_backend
        else:
            os.environ.pop("DB_BACKEND", None)
        if env_sqlite_path is not None:
            os.environ["SQLITE_DB_PATH"] = env_sqlite_path
        else:
            os.environ.pop("SQLITE_DB_PATH", None)


def _init_odds_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS weekly_odds (
            event_id TEXT,
            season INTEGER,
            week INTEGER,
            player_id TEXT,
            market TEXT,
            sportsbook TEXT,
            line REAL,
            price INTEGER,
            as_of TEXT
        )
        """
    )


def _insert_odds(conn, *, season, week, player_id, market, sportsbook, line, price, as_of, event_id="2024_01_HOU_KC"):
    conn.execute(
        "INSERT INTO weekly_odds (event_id, season, week, player_id, market, sportsbook, line, price, as_of) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (event_id, season, week, player_id, market, sportsbook, line, price, as_of),
    )


def test_load_closing_lines_picks_max_as_of_per_key(tmp_path: Path) -> None:
    db_path = tmp_path / "closing.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=250.5, price=-110, as_of="2024-09-01T10:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=255.5, price=-108, as_of="2024-09-01T18:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=248.5, price=-112, as_of="2024-09-01T12:00:00Z",
        )
        conn.commit()

    with use_database(db_path):
        result = load_closing_lines([2024])

    assert len(result) == 1
    row = result.iloc[0]
    assert row["line"] == 255.5
    assert row["as_of"] == "2024-09-01T18:00:00Z"


def test_load_opening_lines_picks_min_as_of_per_key(tmp_path: Path) -> None:
    db_path = tmp_path / "opening.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=250.5, price=-110, as_of="2024-09-01T10:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=255.5, price=-108, as_of="2024-09-01T18:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=248.5, price=-112, as_of="2024-09-01T12:00:00Z",
        )
        conn.commit()

    with use_database(db_path):
        result = load_opening_lines([2024])

    assert len(result) == 1
    row = result.iloc[0]
    assert row["open_line"] == 250.5
    assert row["open_as_of"] == "2024-09-01T10:00:00Z"


def test_open_and_close_are_independent_per_sportsbook_key(tmp_path: Path) -> None:
    """Each (player, market, sportsbook) key opens/closes independently."""
    db_path = tmp_path / "per_book.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2024, week=1, player_id="KC_skyy_moore", market="receiving_yards",
            sportsbook="BookA", line=40.5, price=-110, as_of="2024-09-01T09:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="KC_skyy_moore", market="receiving_yards",
            sportsbook="BookA", line=44.5, price=-105, as_of="2024-09-01T17:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="KC_skyy_moore", market="receiving_yards",
            sportsbook="BookB", line=38.5, price=-115, as_of="2024-09-01T20:00:00Z",
        )
        conn.commit()

    with use_database(db_path):
        closing = load_closing_lines([2024]).set_index("sportsbook")
        opening = load_opening_lines([2024]).set_index("sportsbook")

    assert closing.loc["BookA", "line"] == 44.5
    assert opening.loc["BookA", "open_line"] == 40.5
    # BookB has one snapshot: it is simultaneously its own open and close.
    assert closing.loc["BookB", "line"] == 38.5
    assert opening.loc["BookB", "open_line"] == 38.5


def test_load_closing_lines_scopes_by_requested_seasons(tmp_path: Path) -> None:
    db_path = tmp_path / "seasons.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2023, week=1, player_id="X_player", market="rushing_yards",
            sportsbook="Book", line=60.5, price=-110, as_of="2023-09-01T10:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="X_player", market="rushing_yards",
            sportsbook="Book", line=65.5, price=-110, as_of="2024-09-01T10:00:00Z",
        )
        conn.commit()

    with use_database(db_path):
        result = load_closing_lines([2024])

    assert len(result) == 1
    assert result.iloc[0]["season"] == 2024


def test_load_closing_lines_empty_table_returns_empty_frame(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        conn.commit()

    with use_database(db_path):
        result = load_closing_lines([2024])

    assert result.empty


def test_synthetic_and_unjoinable_snapshots_are_screened_out(tmp_path: Path) -> None:
    """SimBook lines are derived from the realized outcome; grading against
    them is circular. An unjoinable event_id cannot be tied to a game."""
    db_path = tmp_path / "screened.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="SimBook", line=250.5, price=-110, as_of="2024-09-01T10:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=255.5, price=-110, as_of="2024-09-01T10:00:00Z",
            event_id="2024_W01_HOU_cj_stroud",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="RealBook", line=248.5, price=-110, as_of="2024-09-01T10:00:00Z",
        )
        conn.commit()

    with use_database(db_path):
        closing = load_closing_lines([2024])
        opening = load_opening_lines([2024])

    assert closing["sportsbook"].tolist() == ["RealBook"]
    assert opening["sportsbook"].tolist() == ["RealBook"]


def _init_games_table(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS games (game_id TEXT, season INTEGER, kickoff_utc TEXT)")


def test_load_closing_lines_ignores_post_kickoff_snapshot(tmp_path: Path) -> None:
    db_path = tmp_path / "kickoff.db"
    event_id = "2026_01_HOU_KC"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _init_games_table(conn)
        conn.execute("INSERT INTO games VALUES (?, 2026, '2026-09-13T17:00:00Z')", (event_id,))
        _insert_odds(
            conn, season=2026, week=1, player_id="P", market="passing_yards",
            sportsbook="Book", line=250.5, price=-110, as_of="2026-09-12T20:00:00Z",
            event_id=event_id,
        )
        _insert_odds(
            conn, season=2026, week=1, player_id="P", market="passing_yards",
            sportsbook="Book", line=262.5, price=-110, as_of="2026-09-13T05:06:00Z",
            event_id=event_id,
        )
        _insert_odds(
            conn, season=2026, week=1, player_id="P", market="passing_yards",
            sportsbook="Book", line=199.5, price=-110, as_of="2026-09-13T18:30:00Z",
            event_id=event_id,
        )
        conn.commit()

    with use_database(db_path):
        result = load_closing_lines([2026])

    assert len(result) == 1
    assert result.iloc[0]["line"] == 262.5
    assert result.iloc[0]["as_of"] == "2026-09-13T05:06:00Z"


def test_open_and_close_order_by_time_not_string(tmp_path: Path) -> None:
    """12:00-05:00 is 17:00Z: later in real time, though lexically smaller."""
    db_path = tmp_path / "offsets.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=260.5, price=-110, as_of="2024-09-01T12:00:00-05:00",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="HOU_cj_stroud", market="passing_yards",
            sportsbook="Book", line=250.5, price=-110, as_of="2024-09-01T16:00:00+00:00",
        )
        conn.commit()

    with use_database(db_path):
        closing = load_closing_lines([2024])
        opening = load_opening_lines([2024])

    assert closing.iloc[0]["line"] == 260.5
    assert opening.iloc[0]["open_line"] == 250.5


def test_load_opening_lines_orders_by_parsed_timestamp(tmp_path: Path) -> None:
    """09:00-05:00 is 14:00Z, later than 10:00Z though it sorts earlier as text."""
    db_path = tmp_path / "offsets_open.db"
    with sqlite3.connect(db_path) as conn:
        _init_odds_table(conn)
        _insert_odds(
            conn, season=2024, week=1, player_id="P", market="passing_yards",
            sportsbook="Book", line=250.5, price=-110, as_of="2024-09-01T10:00:00Z",
        )
        _insert_odds(
            conn, season=2024, week=1, player_id="P", market="passing_yards",
            sportsbook="Book", line=255.5, price=-110, as_of="2024-09-01T09:00:00-05:00",
        )
        conn.commit()

    with use_database(db_path):
        result = load_opening_lines([2024])

    assert len(result) == 1
    assert result.iloc[0]["open_line"] == 250.5


def test_persisting_one_season_keeps_the_others(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    row = {
        "week": 1, "player_id": "HOU_cj_stroud", "market": "passing_yards",
        "sportsbook": "Book", "line": 250.5, "actual": 260.0, "mu": 255.0,
        "sigma": 40.0, "open_line": 249.5,
    }
    with use_database(db_path):
        MigrationManager(db_path).run()
        assert persist_results(pd.DataFrame([{**row, "season": 2025}])) == 1
        assert persist_results(pd.DataFrame([{**row, "season": 2026}])) == 1
        assert persist_results(pd.DataFrame([{**row, "season": 2026, "actual": 240.0}])) == 1

    with sqlite3.connect(db_path) as conn:
        stored = conn.execute(
            "SELECT season, actual FROM line_accuracy_history ORDER BY season"
        ).fetchall()
    assert stored == [(2025, 260.0), (2026, 240.0)]
