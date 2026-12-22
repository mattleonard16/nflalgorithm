"""The NBA pipeline runs pregame and a past-date run is a leak-free backtest.

Covers:
- a pregame run with no same-day box scores still projects the scheduled slate
- a past-date run produces the same projections whether or not the target
  date's (and later) rows exist, and never reads them
- target-date features describe the target game (rest, back-to-back, home)
- point-in-time defense, pregame-only injuries, the model cutoff guard, and
  calibration fit on the stored p_win with a time holdout

Model estimators are swapped for a small deterministic regressor: the leaks
are in the data plumbing, not the ensemble.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from schema_migrations import MigrationManager
from utils.db import execute, executemany, read_dataframe

TARGET = "2025-01-26"
SEASON = 2024
TEAMS = {
    "BOS": [101, 102, 103, 104],
    "MIA": [201, 202, 203, 204],
}
SCHEDULED_GAME_ID = "0022400777"


@pytest.fixture()
def db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_nba_pregame.db")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", db_path)

    import config as cfg

    monkeypatch.setattr(cfg.config.database, "path", db_path)
    monkeypatch.setattr(cfg.config.database, "backend", "sqlite")

    MigrationManager(db_path).run()

    model_dir = tmp_path / "nba_models"
    model_dir.mkdir()
    monkeypatch.setattr("models.nba.stat_model.MODEL_DIR", model_dir)

    def _small_model(*_args, **_kwargs):
        return GradientBoostingRegressor(n_estimators=25, max_depth=2, random_state=0)

    monkeypatch.setattr("models.nba.stat_model._build_model", _small_model)
    monkeypatch.setattr("models.nba.minutes_model._build_model", _small_model)

    def _no_network(game_date):
        raise AssertionError(f"schedule fetch attempted for {game_date}")

    monkeypatch.setattr("utils.nba_schedule.fetch_schedule_from_api", _no_network)
    return db_path


def _day(offset: int) -> str:
    return (date.fromisoformat(TARGET) + timedelta(days=offset)).isoformat()


def _seed_logs(first_offset: int, last_offset: int) -> None:
    """One BOS–MIA game every other day across the offsets (inclusive)."""
    rows = []
    for k, offset in enumerate(range(first_offset, last_offset + 1, 2)):
        game_date = _day(offset)
        game_id = f"00224{offset + 100:05d}"
        home, away = ("BOS", "MIA") if k % 2 == 0 else ("MIA", "BOS")
        for team, opp in ((home, away), (away, home)):
            sep = "vs." if team == home else "@"
            for slot, pid in enumerate(TEAMS[team]):
                minutes = 34.0 - 6 * slot + (k % 5)
                pts = int(26 - 5 * slot + (k * 3 + pid) % 9)
                rows.append(
                    (
                        pid,
                        f"Player {pid}",
                        team,
                        SEASON,
                        game_id,
                        game_date,
                        f"{team} {sep} {opp}",
                        "W",
                        minutes,
                        pts,
                        4 + (k + slot) % 6,
                        2 + (k + pid) % 5,
                        (k + slot) % 4,
                        8 + slot,
                        16 - 2 * slot + k % 3,
                        3,
                        4,
                        1,
                        0,
                        2,
                        float(k % 7 - 3),
                    )
                )
    executemany(
        """INSERT OR REPLACE INTO nba_player_game_logs (
            player_id, player_name, team_abbreviation, season,
            game_id, game_date, matchup, wl, min,
            pts, reb, ast, fg3m, fgm, fga, ftm, fta,
            stl, blk, tov, plus_minus
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )


def _seed_target_day_logs() -> None:
    """Box scores for the target date itself, wildly unlike the history."""
    rows = []
    for team, opp, sep in (("BOS", "MIA", "vs."), ("MIA", "BOS", "@")):
        for pid in TEAMS[team]:
            rows.append(
                (pid, f"Player {pid}", team, SEASON, SCHEDULED_GAME_ID, TARGET,
                 f"{team} {sep} {opp}", "W", 47.0, 70, 25, 20, 12, 25, 40, 10, 12,
                 3, 3, 1, 30.0)
            )
    executemany(
        """INSERT OR REPLACE INTO nba_player_game_logs (
            player_id, player_name, team_abbreviation, season,
            game_id, game_date, matchup, wl, min,
            pts, reb, ast, fg3m, fgm, fga, ftm, fta,
            stl, blk, tov, plus_minus
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )


def _seed_schedule() -> None:
    from utils.nba_schedule import save_schedule

    save_schedule(
        [{"game_id": SCHEDULED_GAME_ID, "game_date": TARGET, "home_team": "BOS", "away_team": "MIA"}]
    )


def _seed_defense(as_of_date: str, pts_allowed: dict[str, float]) -> None:
    executemany(
        "INSERT OR REPLACE INTO nba_team_defensive_stats "
        "(team_abbreviation, season, as_of_date, def_rating, opp_pts_per100, opp_reb_per100, "
        "opp_ast_per100, opp_fg3m_per100, games_played, opp_pace) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (team, SEASON, as_of_date, 110.0, value, 44.0, 25.0, 12.0, 20, 95.0 + value / 20)
            for team, value in pts_allowed.items()
        ],
    )


def _projections() -> pd.DataFrame:
    return read_dataframe(
        "SELECT player_id, market, game_id, projected_value, sigma, confidence, "
        "predicted_minutes FROM nba_projections WHERE game_date = ? "
        "ORDER BY market, player_id",
        [TARGET],
    )


# ---------------------------------------------------------------------------
# Pregame: no same-day logs
# ---------------------------------------------------------------------------


def test_pregame_run_with_no_same_day_logs_produces_projections(db):
    """The slate comes from the schedule, so an empty target date still projects."""
    from models.nba.stat_model import predict, train

    _seed_logs(-50, -1)
    _seed_schedule()
    assert read_dataframe(
        "SELECT COUNT(*) AS n FROM nba_player_game_logs WHERE game_date = ?", [TARGET]
    )["n"].iloc[0] == 0

    train("pts", cutoff_date=TARGET)
    written = predict("pts", TARGET)

    proj = _projections()
    expected = sorted(TEAMS["BOS"] + TEAMS["MIA"])
    assert written == len(expected)
    assert sorted(proj["player_id"].tolist()) == expected
    assert set(proj["game_id"]) == {SCHEDULED_GAME_ID}
    assert proj["projected_value"].gt(0).all()
    assert proj["predicted_minutes"].notna().all()


def test_pregame_slate_is_never_built_from_target_date_logs(db, monkeypatch):
    """Without a schedule, a not-yet-complete date has no slate at all."""
    from utils import nba_schedule

    _seed_logs(-20, -1)
    _seed_target_day_logs()
    monkeypatch.setattr(nba_schedule, "nba_today", lambda: TARGET)

    assert nba_schedule.get_slate(TARGET, fetch=False) == []


# ---------------------------------------------------------------------------
# Past date: leak-free backtest
# ---------------------------------------------------------------------------


def _run_past_date_predict(monkeypatch) -> pd.DataFrame:
    from scripts import nba_production_runner

    # The run must look historical: TARGET is in the past.
    monkeypatch.setattr("utils.nba_schedule.nba_today", lambda: _day(30))
    result = nba_production_runner.stage_predict(TARGET, SEASON)
    assert result["status"] == "ok", result
    return _projections()


def test_past_date_backtest_matches_run_without_target_or_later_rows(db, tmp_path, monkeypatch):
    """Projections for D are identical whether D's and later games exist or not."""
    _seed_logs(-50, -1)
    _seed_schedule()
    _seed_defense(_day(-4), {"BOS": 108.0, "MIA": 114.0})

    # The future relative to D: D's own box scores, later games, a defense
    # snapshot that includes D, and a post-game DNP read off D's box score.
    _seed_target_day_logs()
    _seed_logs(2, 12)
    _seed_defense(TARGET, {"BOS": 130.0, "MIA": 90.0})
    _seed_defense(_day(5), {"BOS": 90.0, "MIA": 130.0})
    executemany(
        "INSERT INTO nba_injuries (player_id, player_name, team, game_date, status, reason, "
        "source, scraped_at) VALUES (?, ?, ?, ?, 'OUT', 'DNP', 'game_logs', ?)",
        [(101, "Player 101", "BOS", TARGET, f"{_day(1)}T03:00:00+00:00")],
    )

    with_future = _run_past_date_predict(monkeypatch)
    assert len(with_future) == 4 * len(TEAMS["BOS"] + TEAMS["MIA"])

    execute("DELETE FROM nba_projections")
    execute("DELETE FROM nba_player_game_logs WHERE game_date >= ?", (TARGET,))
    execute("DELETE FROM nba_team_defensive_stats WHERE as_of_date >= ?", (TARGET,))
    execute("DELETE FROM nba_injuries")
    for artifact in (tmp_path / "nba_models").iterdir():
        artifact.unlink()

    without_future = _run_past_date_predict(monkeypatch)
    pd.testing.assert_frame_equal(with_future, without_future)


def test_past_date_backtest_never_reads_target_date_rows(db, monkeypatch):
    """Every frame the models read is dated strictly before D."""
    import models.nba.minutes_model as minutes_model
    import models.nba.stat_model as stat_model
    import utils.nba_defense as nba_defense
    import utils.nba_schedule as nba_schedule

    _seed_logs(-50, -1)
    _seed_schedule()
    _seed_defense(_day(-4), {"BOS": 108.0, "MIA": 114.0})
    _seed_target_day_logs()
    _seed_logs(2, 12)
    _seed_defense(TARGET, {"BOS": 130.0, "MIA": 90.0})

    seen: list[tuple[str, str]] = []

    def _spy(module):
        original = module.read_dataframe

        def wrapper(sql, params=None, *args, **kwargs):
            df = original(sql, params, *args, **kwargs)
            if "game_date" in df.columns and not df.empty and "nba_schedule" not in sql:
                seen.append((module.__name__, str(pd.to_datetime(df["game_date"]).max().date())))
            return df

        monkeypatch.setattr(module, "read_dataframe", wrapper)

    for module in (stat_model, minutes_model, nba_schedule):
        _spy(module)

    snapshots: list[str] = []
    original_attach = nba_defense.load_defense_snapshots

    def snapshot_spy(columns, before=None):
        snaps = original_attach(columns, before=before)
        snapshots.extend(snaps["as_of_date"].astype(str).tolist())
        return snaps

    monkeypatch.setattr(nba_defense, "load_defense_snapshots", snapshot_spy)

    _run_past_date_predict(monkeypatch)

    assert seen, "spy saw no reads"
    leaked = [(m, d) for m, d in seen if d >= TARGET]
    assert leaked == [], f"read rows dated on/after {TARGET}: {leaked}"
    # Snapshots dated D or later may be loaded, but none may be joined:
    # the invariance test above proves they do not change a single value.
    assert any(s < TARGET for s in snapshots)


# ---------------------------------------------------------------------------
# Target-date features describe the target game
# ---------------------------------------------------------------------------


def test_target_row_features_describe_the_target_game(db):
    from models.nba.stat_model import build_slate_features

    _seed_logs(-21, -1)  # last game on D-1, so D is a back-to-back
    games = [{"game_id": SCHEDULED_GAME_ID, "game_date": TARGET, "home_team": "MIA", "away_team": "BOS"}]

    rows, history = build_slate_features("pts", TARGET, games)

    assert history["game_date"].max() < TARGET
    bos = rows[rows["team_abbreviation"] == "BOS"]
    mia = rows[rows["team_abbreviation"] == "MIA"]
    assert set(bos["days_rest"]) == {1.0}
    assert set(bos["b2b"]) == {1}
    assert set(bos["home_game"]) == {0}
    assert set(mia["home_game"]) == {1}
    assert set(bos["opponent"]) == {"MIA"}
    assert set(bos["opp_b2b"]) == {1}

    # Rolling windows end with the D-1 game rather than the one before it.
    player = 101
    hist = history[history["player_id"] == player].sort_values("game_date")
    target_avg = float(rows.loc[rows["player_id"] == player, "pts_last5_avg"].iloc[0])
    expected = float(hist["pts"].ewm(span=5, min_periods=1).mean().iloc[-1])
    assert target_avg == pytest.approx(expected)


def test_minutes_model_target_row_resets_home_and_rest(db):
    from models.nba.minutes_model import FEATURE_COLS, MinutesModel, _engineer_features
    from utils.nba_schedule import append_target_rows

    _seed_logs(-21, -1)
    history = read_dataframe(
        "SELECT player_id, player_name, team_abbreviation, season, game_id, game_date, "
        "matchup, min FROM nba_player_game_logs WHERE game_date < ?",
        [TARGET],
    )
    last_home = history[history["game_date"] == _day(-1)].set_index("player_id")["matchup"]
    assert "vs." in last_home.loc[101]  # BOS were home on D-1

    slate = MinutesModel._slate_frame(
        history,
        TARGET,
        [{"player_id": 101, "team": "BOS", "opponent": "MIA", "home_game": 0, "game_id": "g"}],
    )
    feats = _engineer_features(append_target_rows(history, slate, TARGET))
    row = feats[feats["_is_target"].astype(bool)].iloc[0]

    assert row["home_game"] == 0
    assert row["days_rest"] == 1
    assert row["b2b"] == 1
    assert row["games_last_7_days"] == 4  # D-7, D-5, D-3, D-1
    assert set(FEATURE_COLS) - {"opp_pace_normalized"} <= set(feats.columns)


# ---------------------------------------------------------------------------
# Training cutoff and model guard
# ---------------------------------------------------------------------------


def test_train_cutoff_excludes_target_and_later_games(db, monkeypatch):
    import models.nba.stat_model as stat_model

    _seed_logs(-30, -1)
    _seed_target_day_logs()
    _seed_logs(2, 10)

    fitted: list[pd.DataFrame] = []
    original = stat_model.load_training_logs

    def spy(select_cols, market, cutoff_date):
        df = original(select_cols, market, cutoff_date)
        fitted.append(df)
        return df

    monkeypatch.setattr(stat_model, "load_training_logs", spy)
    stat_model.train("pts", cutoff_date=TARGET)

    assert fitted and fitted[0]["game_date"].max() < TARGET
    meta = json.loads((stat_model.MODEL_DIR / "pts_model.joblib.meta.json").read_text())
    assert meta["trained_through"] == fitted[0]["game_date"].max()
    assert meta["cutoff_date"] == TARGET


def test_predict_refuses_a_model_that_saw_the_target_date(db):
    from models.nba.stat_model import predict, train

    _seed_logs(-30, -1)
    _seed_target_day_logs()
    _seed_schedule()
    train("pts")  # no cutoff: trains through TARGET

    assert predict("pts", TARGET) == 0
    assert _projections().empty


def test_minutes_model_train_cutoff(db):
    from models.nba.minutes_model import _load_game_logs

    _seed_logs(-20, -1)
    _seed_target_day_logs()
    df = _load_game_logs(db, cutoff_date=TARGET)
    assert not df.empty and df["game_date"].max() < TARGET


# ---------------------------------------------------------------------------
# Point-in-time defense
# ---------------------------------------------------------------------------


def test_defense_joins_only_snapshots_dated_before_the_game(db):
    from utils.nba_defense import attach_point_in_time

    _seed_defense(_day(-10), {"BOS": 100.0, "MIA": 120.0})
    _seed_defense(TARGET, {"BOS": 120.0, "MIA": 100.0})  # may include game D

    rows = pd.DataFrame(
        {
            "game_date": [_day(-12), TARGET, _day(1)],
            "opponent": ["MIA", "MIA", "MIA"],
        }
    )
    out = attach_point_in_time(rows, {"opp_pts_per100": "z"})

    assert out["z"].tolist()[0] == 0.0  # no earlier snapshot: neutral
    assert out["z"].tolist()[1] > 0  # D reads the D-10 snapshot (MIA allowed more)
    assert out["z"].tolist()[2] < 0  # D+1 may read the D snapshot


# ---------------------------------------------------------------------------
# Injuries: pregame only
# ---------------------------------------------------------------------------


def test_postgame_dnps_never_feed_the_usage_boost(db):
    from utils.nba_injury_adjustments import _get_out_players

    executemany(
        "INSERT INTO nba_injuries (player_id, player_name, team, game_date, status, reason, "
        "source, scraped_at) VALUES (?, ?, 'BOS', ?, 'OUT', ?, ?, ?)",
        [
            (101, "Player 101", TARGET, "DNP", "game_logs", f"{_day(1)}T03:00:00+00:00"),
            (102, "Player 102", TARGET, "Knee", "espn_injury_report", f"{TARGET}T16:00:00+00:00"),
            (103, "Player 103", TARGET, "Ankle", "espn_injury_report", f"{_day(1)}T02:00:00+00:00"),
        ],
    )
    out = _get_out_players("BOS", TARGET)
    assert [int(p["player_id"]) for p in out] == [102]


def test_market_shares_exclude_target_date_box_scores(db):
    from utils.nba_injury_adjustments import _get_team_market_shares

    _seed_logs(-20, -1)
    before = _get_team_market_shares("BOS", "pts", SEASON, before_date=TARGET)
    _seed_target_day_logs()
    after = _get_team_market_shares("BOS", "pts", SEASON, before_date=TARGET)
    assert before == after


def test_injuries_stage_skips_past_dates_and_never_reads_box_scores(db, monkeypatch):
    from scripts import ingest_nba_injuries, nba_production_runner

    monkeypatch.setattr("utils.nba_schedule.nba_today", lambda: _day(30))
    monkeypatch.setattr(
        ingest_nba_injuries,
        "detect_dnps",
        lambda *_: (_ for _ in ()).throw(AssertionError("box-score DNPs read")),
    )
    result = nba_production_runner.stage_injuries(TARGET, SEASON)
    assert result["status"] == "skipped"


def test_pregame_report_parsing_and_replacement(db, monkeypatch):
    from scripts import ingest_nba_injuries as inj

    _seed_logs(-10, -1)
    monkeypatch.setattr(inj, "nba_today", lambda: TARGET)
    monkeypatch.setattr(inj, "_team_name_to_abbreviation", lambda: {"boston celtics": "BOS"})
    payload = {
        "injuries": [
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {"athlete": {"displayName": "Player 101"}, "status": "Out", "shortComment": "Knee"},
                    {"athlete": {"displayName": "Player 102"}, "status": "Day-To-Day"},
                    {"athlete": {"displayName": "Nobody Known"}, "status": "Out"},
                ],
            }
        ]
    }
    rows = inj.fetch_pregame_injury_report(TARGET, payload=payload)
    assert [(r["player_id"], r["status"]) for r in rows] == [(101, "OUT"), (102, "QUESTIONABLE")]
    assert all(r["source"] == "espn_injury_report" for r in rows)

    inj.save_pregame_report(rows, TARGET)
    # A later report without 101 (upgraded) replaces the earlier one.
    inj.save_pregame_report(rows[1:], TARGET)
    stored = read_dataframe("SELECT player_id FROM nba_injuries WHERE game_date = ?", [TARGET])
    assert stored["player_id"].tolist() == [102]

    # Past dates get nothing rather than today's statuses.
    assert inj.fetch_pregame_injury_report(_day(-1), payload=payload) == []


# ---------------------------------------------------------------------------
# Calibration: fit on stored p_win, holdout by time
# ---------------------------------------------------------------------------


def _seed_outcomes(rows: list[tuple[str, float, str]]) -> None:
    executemany(
        "INSERT INTO nba_bet_outcomes (bet_id, season, game_date, player_id, player_name, market, "
        "sportsbook, side, line, price, result, edge_at_placement, p_win, recorded_at) "
        "VALUES (?, 2024, ?, 1, 'P', 'pts', 'FD', 'over', 20.5, -110, ?, 0.9, ?, 'now')",
        [(f"b{i}", d, res, p) for i, (d, p, res) in enumerate(rows)],
    )


def test_calibration_fits_on_stored_p_win_not_edge(db):
    from utils.nba_calibration import NBACalibrator

    # edge_at_placement is a constant 0.9 (edge + 0.5 would clip to 1.0);
    # p_win carries the signal: 0.3 loses, 0.7 wins.
    _seed_outcomes(
        [(_day(-30 + i % 20), 0.3, "loss") for i in range(40)]
        + [(_day(-30 + i % 20), 0.7, "win") for i in range(40)]
        + [(_day(-30), 0.5, "push") for _ in range(10)]
    )
    cal = NBACalibrator()
    counts = cal.fit(min_samples=50)
    assert counts == {"pts": 80}  # pushes excluded
    assert cal.calibrate(0.3, "pts") == pytest.approx(0.0)
    assert cal.calibrate(0.7, "pts") == pytest.approx(1.0)


def test_calibration_holdout_is_out_of_time(db):
    from scripts.train_nba_calibration import _holdout_brier
    from utils.nba_calibration import holdout_cutoff, load_calibration_outcomes

    early = [(_day(-40 + i % 20), 0.6, "win" if i % 5 else "loss") for i in range(100)]
    late = [(_day(-5 + i % 5), 0.6, "loss") for i in range(25)]
    _seed_outcomes(early + late)

    cutoff = holdout_cutoff(load_calibration_outcomes()["game_date"], 0.2)
    assert cutoff is not None and cutoff > max(d for d, _, _ in early)

    result = _holdout_brier("pts", cutoff)
    assert result["n"] == len(late)
    # Fit on early dates only (80% wins at p=0.6), scored on all-loss late dates.
    assert result["calibrated"] == pytest.approx(0.8**2, abs=1e-6)
    assert result["raw"] == pytest.approx(0.6**2, abs=1e-6)


def test_grading_records_pre_calibration_p_win(db):
    from scripts.record_nba_outcomes import grade_nba_bets

    _seed_logs(-1, -1)
    executemany(
        "INSERT INTO nba_materialized_value_view (season, game_date, player_id, player_name, "
        "team, event_id, market, sportsbook, line, over_price, under_price, mu, sigma, p_win, "
        "p_win_raw, edge_percentage, expected_roi, kelly_fraction, confidence, generated_at, side) "
        "VALUES (?, ?, ?, ?, 'BOS', 'e1', 'pts', 'FD', 10.5, -110, -110, 20.0, 5.0, ?, ?, "
        "0.1, 0.1, 0.02, 0.8, 'now', 'over')",
        [
            (SEASON, _day(-1), 101, "Player 101", 0.71, 0.64),
            (SEASON, _day(-1), 102, "Player 102", 0.66, None),
        ],
    )
    by_player = {o["player_id"]: o["p_win"] for o in grade_nba_bets(_day(-1))}
    assert by_player == {101: 0.64, 102: 0.66}


# ---------------------------------------------------------------------------
# No feature reads its own game's box score
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["pts", "reb", "ast", "fg3m"])
def test_stat_features_do_not_depend_on_their_own_game(db, market):
    """Rewriting one game's box score leaves that game's feature row unchanged."""
    from models.nba.stat_model import _engineer_features, get_feature_cols

    _seed_logs(-30, -1)
    logs = read_dataframe("SELECT * FROM nba_player_game_logs")
    game = logs["game_date"].max()
    mutated = logs.copy()
    on_game = mutated["game_date"] == game
    for col in ("min", "pts", "reb", "ast", "fg3m", "fga"):
        mutated.loc[on_game, col] = mutated.loc[on_game, col] * 3 + 7

    # Defense comes from snapshots, covered by the point-in-time tests above.
    cols = [c for c in get_feature_cols(market) if not c.startswith(("opp_def", "opp_pace"))]
    a = _engineer_features(logs, market)
    b = _engineer_features(mutated, market)
    pick = lambda df: df[df["game_date"] == pd.Timestamp(game)].sort_values("player_id")[cols]  # noqa: E731
    pd.testing.assert_frame_equal(pick(a).reset_index(drop=True), pick(b).reset_index(drop=True))


def test_minutes_features_do_not_depend_on_their_own_game(db):
    from models.nba.minutes_model import FEATURE_COLS, _engineer_features

    _seed_logs(-30, -1)
    logs = read_dataframe("SELECT * FROM nba_player_game_logs")
    game = logs["game_date"].max()
    mutated = logs.copy()
    mutated.loc[mutated["game_date"] == game, "min"] = 1.0

    cols = [c for c in FEATURE_COLS if c != "opp_pace_normalized"]
    a = _engineer_features(logs)
    b = _engineer_features(mutated)
    pick = lambda df: df[df["game_date"] == pd.Timestamp(game)].sort_values("player_id")[cols]  # noqa: E731
    pd.testing.assert_frame_equal(pick(a).reset_index(drop=True), pick(b).reset_index(drop=True))


def test_players_ruled_out_pregame_get_no_projection(db):
    from models.nba.stat_model import build_slate_features

    _seed_logs(-30, -1)
    executemany(
        "INSERT INTO nba_injuries (player_id, player_name, team, game_date, status, reason, "
        "source, scraped_at) VALUES (?, ?, 'BOS', ?, ?, '', ?, ?)",
        [
            (101, "Player 101", TARGET, "OUT", "espn_injury_report", f"{TARGET}T15:00:00+00:00"),
            (102, "Player 102", TARGET, "QUESTIONABLE", "espn_injury_report", f"{TARGET}T15:00:00+00:00"),
            (103, "Player 103", TARGET, "OUT", "game_logs", f"{_day(1)}T03:00:00+00:00"),
        ],
    )
    games = [{"game_id": SCHEDULED_GAME_ID, "game_date": TARGET, "home_team": "BOS", "away_team": "MIA"}]
    rows, _ = build_slate_features("pts", TARGET, games)
    ids = set(rows["player_id"].astype(int))
    assert 101 not in ids
    assert {102, 103} <= ids  # questionable plays; post-game DNPs are not pregame news
