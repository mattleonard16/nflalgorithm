"""Grading and CLV persistence for NFL bets (scripts/record_outcomes.py).

Each test builds a throwaway SQLite database, seeds the tables grading reads
(`materialized_value_view`, `player_stats_enhanced`, `nfl_roster_players`,
`games`, `weekly_odds`) and checks what `grade_bets`, `compute_and_save_clv`
and `save_outcomes` return or persist. `grade_bets` reads the real clock to
decide which games have finished, so kickoffs are set relative to now.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from config import config
from schema_migrations import MigrationManager
from scripts.record_outcomes import (
    compute_and_save_clv,
    grade_bets,
    save_outcomes,
    settle_user_bets,
)
from utils.db import execute, fetchall, fetchone

SEASON = 2025
WEEK = 5
FINAL_GAME = "2025_05_NE_BUF"
PENDING_GAME = "2025_05_KC_LV"

NOW = datetime.now(timezone.utc)
# Two days back clears the four-hour settle margin in utils/game_completion.py.
PAST_KICKOFF = NOW - timedelta(days=2)
FUTURE_KICKOFF = NOW + timedelta(days=2)


@pytest.fixture()
def db(tmp_path, monkeypatch) -> str:
    db_path = str(tmp_path / "record-outcomes.db")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", db_path)
    monkeypatch.setattr(config.database, "backend", "sqlite")
    monkeypatch.setattr(config.database, "path", db_path)
    MigrationManager(db_path).run()
    return db_path


@pytest.fixture()
def final_game(db) -> str:
    _game(FINAL_GAME, PAST_KICKOFF)
    return FINAL_GAME


def _game(game_id: str, kickoff: datetime) -> None:
    _, _, away, home = game_id.split("_")
    execute(
        "INSERT INTO games (game_id, season, week, home_team, away_team, kickoff_utc, game_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (game_id, SEASON, WEEK, home, away, kickoff.isoformat(), kickoff.date().isoformat()),
    )


def _bet(
    player_id: str,
    *,
    event_id: str = FINAL_GAME,
    market: str = "receiving_yards",
    line: float = 64.5,
    price: int = -110,
    side: str = "over",
    edge: float = 0.10,
    implied_prob: float | None = None,
    implied_prob_under: float | None = None,
) -> None:
    execute(
        """
        INSERT INTO materialized_value_view (
            season, week, player_id, event_id, market, sportsbook, line, price, side,
            mu, sigma, p_win, implied_prob, implied_prob_under,
            edge_percentage, expected_roi, kelly_fraction, stake, generated_at
        ) VALUES (
            ?, ?, ?, ?, ?, 'DraftKings', ?, ?, ?, 70.0, 20.0, 0.55, ?, ?, ?, 0.05, 0.02, 20.0, ?
        )
        """,
        (
            SEASON, WEEK, player_id, event_id, market, line, price, side,
            implied_prob, implied_prob_under, edge, NOW.isoformat(),
        ),
    )


def _stat(
    player_id: str,
    team: str,
    *,
    name: str = "Test Player",
    gsis_id: str | None = None,
    **stats: float,
) -> None:
    columns = ["player_id", "gsis_id", "season", "week", "name", "team", "position", *stats]
    values = (player_id, gsis_id, SEASON, WEEK, name, team, "WR", *stats.values())
    execute(
        f"INSERT INTO player_stats_enhanced ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})",
        values,
    )


def _roster(gsis_id: str, player_id: str, team: str) -> None:
    execute(
        "INSERT INTO nfl_roster_players "
        "(season, gsis_id, player_id, player_name, team, position, updated_at) "
        "VALUES (?, ?, ?, 'Test Player', ?, 'QB', ?)",
        (SEASON, gsis_id, player_id, team, NOW.isoformat()),
    )


def _odds(
    player_id: str,
    line: float,
    as_of: datetime,
    *,
    price: int = -110,
    under_price: int | None = None,
) -> None:
    execute(
        """
        INSERT INTO weekly_odds (
            event_id, season, week, player_id, market, sportsbook,
            line, price, under_price, as_of
        ) VALUES (?, ?, ?, ?, 'receiving_yards', 'DraftKings', ?, ?, ?, ?)
        """,
        (FINAL_GAME, SEASON, WEEK, player_id, line, price, under_price, as_of.isoformat()),
    )


# ---------------------------------------------------------------------------
# grade_bets
# ---------------------------------------------------------------------------


def test_a_bet_in_a_finished_game_is_graded_against_the_stat_line(final_game):
    _bet("BUF_receiver_a", line=64.5, price=-110)
    _stat("BUF_receiver_a", "BUF", name="Receiver A", receiving_yards=71.0)

    [outcome] = grade_bets(SEASON, WEEK)

    assert outcome["result"] == "win"
    assert outcome["actual_result"] == pytest.approx(71.0)
    assert outcome["profit_units"] == pytest.approx(100 / 110)
    assert outcome["player_name"] == "Receiver A"


def test_bets_in_a_game_that_has_not_finished_are_skipped_not_pushed(final_game):
    _game(PENDING_GAME, FUTURE_KICKOFF)
    _bet("BUF_receiver_a")
    _bet("LV_receiver_b", event_id=PENDING_GAME)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)

    outcomes = grade_bets(SEASON, WEEK)

    assert [o["player_id"] for o in outcomes] == ["BUF_receiver_a"]


def test_a_week_with_no_finished_game_grades_nothing(db):
    _game(PENDING_GAME, FUTURE_KICKOFF)
    _bet("LV_receiver_b", event_id=PENDING_GAME)

    assert grade_bets(SEASON, WEEK) == []


def test_include_unfinished_grades_bets_regardless_of_game_state(db):
    _game(PENDING_GAME, FUTURE_KICKOFF)
    _bet("LV_receiver_b", event_id=PENDING_GAME)

    [outcome] = grade_bets(SEASON, WEEK, include_unfinished=True)

    assert outcome["player_id"] == "LV_receiver_b"
    assert outcome["result"] == "push"


def test_stat_rows_are_matched_to_bets_through_gsis_id(db):
    # Stats mint the id from nflverse's abbreviated name, bets from the roster's
    # full name. Only gsis_id ties the two together.
    _game("2025_05_SF_LAR", PAST_KICKOFF)
    _roster("00-0000001", "LAR_matthew_stafford", "LAR")
    _bet(
        "LAR_matthew_stafford",
        event_id="2025_05_SF_LAR",
        market="passing_yards",
        line=250.5,
    )
    _stat("LAR_m_stafford", "LAR", gsis_id="00-0000001", passing_yards=301.0)

    [outcome] = grade_bets(SEASON, WEEK)

    assert outcome["result"] == "win"
    assert outcome["actual_result"] == pytest.approx(301.0)


def test_a_player_without_a_stat_row_in_a_finished_game_is_a_push(final_game):
    _bet("BUF_receiver_a")
    _bet("BUF_inactive_receiver")
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)

    outcomes = {o["player_id"]: o for o in grade_bets(SEASON, WEEK)}
    inactive = outcomes["BUF_inactive_receiver"]

    assert inactive["result"] == "push"
    assert inactive["profit_units"] == 0.0
    assert inactive["actual_result"] is None


def _snapshot(gsis_id: str, player_id: str, team: str) -> None:
    execute(
        "INSERT INTO nfl_player_context_snapshots "
        "(season, week, gsis_id, player_id, team, position, prior_source, captured_at) "
        "VALUES (?, ?, ?, ?, ?, 'WR', 'test', ?)",
        (SEASON, WEEK, gsis_id, player_id, team, NOW.isoformat()),
    )


def test_a_traded_player_is_graded_under_the_id_of_the_graded_week(db):
    # Bet minted as NYJ_garrett_wilson; the roster upsert has since rewritten
    # the season row to his new club. The week's snapshot still holds NYJ.
    _game("2025_05_NYJ_BUF", PAST_KICKOFF)
    _roster("00-0037000", "DAL_garrett_wilson", "DAL")
    _snapshot("00-0037000", "NYJ_garrett_wilson", "NYJ")
    _bet("NYJ_garrett_wilson", event_id="2025_05_NYJ_BUF", line=64.5)
    _stat("NYJ_g_wilson", "NYJ", gsis_id="00-0037000", receiving_yards=90.0)

    [outcome] = grade_bets(SEASON, WEEK)

    assert outcome["result"] == "win"
    assert outcome["actual_result"] == pytest.approx(90.0)


def test_a_bet_no_identity_source_knows_is_left_ungraded_not_pushed(final_game, capsys):
    # The roster only knows the post-trade id and there is no snapshot, so the
    # bet's id ties to no player. It must not be booked as a settled push.
    _roster("00-0037000", "DAL_garrett_wilson", "DAL")
    _roster("00-0000002", "BUF_receiver_a", "BUF")
    _bet("BUF_receiver_a")
    _bet("NYJ_garrett_wilson")
    _stat("BUF_r_a", "BUF", gsis_id="00-0000002", receiving_yards=71.0)
    _stat("DAL_g_wilson", "DAL", gsis_id="00-0037000", receiving_yards=90.0)

    outcomes = grade_bets(SEASON, WEEK)

    assert [o["player_id"] for o in outcomes] == ["BUF_receiver_a"]
    assert "1 bet(s) left ungraded" in capsys.readouterr().out


def test_an_identified_player_without_a_stat_row_is_still_a_push(final_game):
    _roster("00-0000002", "BUF_receiver_a", "BUF")
    _roster("00-0000003", "BUF_inactive_receiver", "BUF")
    _bet("BUF_receiver_a")
    _bet("BUF_inactive_receiver")
    _stat("BUF_r_a", "BUF", gsis_id="00-0000002", receiving_yards=71.0)

    outcomes = {o["player_id"]: o for o in grade_bets(SEASON, WEEK)}

    assert outcomes["BUF_receiver_a"]["result"] == "win"
    assert outcomes["BUF_inactive_receiver"]["result"] == "push"
    assert outcomes["BUF_inactive_receiver"]["profit_units"] == 0.0


def test_an_under_bet_wins_when_the_stat_lands_below_the_line(final_game):
    _bet("BUF_receiver_a", side="under", line=64.5)
    _stat("BUF_receiver_a", "BUF", receiving_yards=50.0)

    [outcome] = grade_bets(SEASON, WEEK)

    assert (outcome["side"], outcome["result"]) == ("under", "win")


@pytest.mark.parametrize(
    ("edge_fraction", "tier"),
    [(0.40, "HIGH"), (0.10, "MEDIUM"), (0.05, "LOW"), (0.01, "MINIMAL")],
)
def test_confidence_tier_reads_the_stored_edge_as_a_fraction(final_game, edge_fraction, tier):
    _bet("BUF_receiver_a", edge=edge_fraction)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)

    [outcome] = grade_bets(SEASON, WEEK)

    assert outcome["confidence_tier"] == tier


def test_a_bet_on_an_unknown_market_is_left_ungraded(final_game):
    _bet("BUF_receiver_a")
    _bet("BUF_receiver_a", market="longest_reception")
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)

    assert [o["market"] for o in grade_bets(SEASON, WEEK)] == ["receiving_yards"]


def test_anytime_touchdown_counts_rushing_and_receiving_scores(final_game):
    _bet("BUF_back_a", market="anytime_touchdown", line=0.5, price=150)
    _stat("BUF_back_a", "BUF", rushing_tds=0, receiving_tds=1)

    [outcome] = grade_bets(SEASON, WEEK)

    assert outcome["result"] == "win"
    assert outcome["profit_units"] == pytest.approx(1.5)


def test_regrading_a_week_reuses_the_same_bet_ids(final_game):
    _bet("BUF_receiver_a")
    _bet("BUF_receiver_c", line=40.5)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)

    first = {o["bet_id"] for o in grade_bets(SEASON, WEEK)}
    second = {o["bet_id"] for o in grade_bets(SEASON, WEEK)}

    assert first == second


def test_over_and_under_on_the_same_prop_get_distinct_bet_ids(final_game):
    _bet("BUF_receiver_a", side="over")
    _bet("BUF_receiver_a", side="under")
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)

    assert len({o["bet_id"] for o in grade_bets(SEASON, WEEK)}) == 2


# ---------------------------------------------------------------------------
# compute_and_save_clv
# ---------------------------------------------------------------------------


def _graded_receiver(line: float = 64.5) -> list[dict]:
    _bet("BUF_receiver_a", line=line)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    return grade_bets(SEASON, WEEK)


def test_clv_is_unknown_when_no_odds_were_scraped(final_game):
    outcomes = _graded_receiver()

    assert compute_and_save_clv(SEASON, WEEK, outcomes) is None
    assert fetchone("SELECT COUNT(*) FROM clv_weekly")[0] == 0


def test_a_prop_scraped_once_records_no_clv(final_game):
    outcomes = _graded_receiver()
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(hours=2))

    assert compute_and_save_clv(SEASON, WEEK, outcomes) is None
    assert fetchone("SELECT COUNT(*) FROM clv_weekly")[0] == 0


def test_an_unmoved_line_records_zero_clv(final_game):
    [outcome] = _graded_receiver(line=64.5)
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(days=1))
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(hours=1))

    average = compute_and_save_clv(SEASON, WEEK, [outcome])

    row = fetchone(
        "SELECT close_line, clv_bp FROM clv_weekly WHERE bet_id = ?", (outcome["bet_id"],)
    )
    assert average == 0.0
    assert tuple(row) == (64.5, 0.0)


def test_the_close_is_the_last_snapshot_before_kickoff(final_game):
    [outcome] = _graded_receiver()
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(days=1))
    _odds("BUF_receiver_a", 66.5, PAST_KICKOFF - timedelta(hours=1))
    # An in-game quote reflects the score, not the pregame market.
    _odds("BUF_receiver_a", 80.5, PAST_KICKOFF + timedelta(hours=1))

    compute_and_save_clv(SEASON, WEEK, [outcome])

    row = fetchone("SELECT close_line FROM clv_weekly WHERE bet_id = ?", (outcome["bet_id"],))
    assert row[0] == 66.5


def test_the_weekly_clv_average_leaves_out_bets_without_a_close(final_game):
    _bet("BUF_receiver_a", line=64.5)
    _bet("BUF_receiver_b", line=40.5)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    outcomes = grade_bets(SEASON, WEEK)
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(days=1))
    _odds("BUF_receiver_a", 66.5, PAST_KICKOFF - timedelta(hours=1))
    # One scrape is no close; averaging it in as 0 would halve the week's CLV.
    _odds("BUF_receiver_b", 40.5, PAST_KICKOFF - timedelta(hours=1))

    average = compute_and_save_clv(SEASON, WEEK, outcomes)

    [(stored_bp,)] = fetchall("SELECT clv_bp FROM clv_weekly")
    assert stored_bp != 0.0
    assert average == pytest.approx(stored_bp)


def test_an_over_taken_below_the_closing_line_beat_the_close(final_game):
    outcomes = _graded_receiver(line=64.5)
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(days=1))
    _odds("BUF_receiver_a", 67.5, PAST_KICKOFF - timedelta(hours=1))

    assert compute_and_save_clv(SEASON, WEEK, outcomes) > 0


def test_a_two_sided_close_records_clv_for_a_one_sided_entry(final_game):
    outcomes = _graded_receiver(line=64.5)
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(days=1), under_price=-110)
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(hours=1), under_price=-110)

    assert compute_and_save_clv(SEASON, WEEK, outcomes) == 0.0


def test_a_price_move_is_graded_off_the_stored_entry_market_probability(final_game):
    """The view stores the de-vigged pair the bet was priced on and no under
    price. grade_bets must carry that pair to CLV, or every bet falls back to
    the model curve, which reads a pure price move at one line as 0."""
    _bet("BUF_receiver_a", line=64.5, implied_prob=0.5, implied_prob_under=0.5)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    [outcome] = grade_bets(SEASON, WEEK)
    _odds("BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(days=1), under_price=-110)
    _odds(
        "BUF_receiver_a", 64.5, PAST_KICKOFF - timedelta(hours=1),
        price=-140, under_price=120,
    )

    average = compute_and_save_clv(SEASON, WEEK, [outcome])

    raw_over, raw_under = 140 / 240, 100 / 220
    expected_bp = (raw_over / (raw_over + raw_under) - 0.5) * 10_000
    assert average == pytest.approx(expected_bp, abs=1e-2)
    assert average > 0


# ---------------------------------------------------------------------------
# save_outcomes
# ---------------------------------------------------------------------------


def _weekly_performance(columns: str) -> tuple:
    row = fetchone(
        f"SELECT {columns} FROM weekly_performance WHERE season = ? AND week = ?",
        (SEASON, WEEK),
    )
    assert row is not None, "save_outcomes wrote no weekly_performance row"
    return tuple(row)


def test_weekly_roi_counts_only_settled_bets_as_units_risked(final_game):
    _bet("BUF_receiver_a", line=64.5)
    _bet("BUF_receiver_b", line=64.5)
    _bet("BUF_receiver_c", line=65.0)
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    _stat("BUF_receiver_b", "BUF", receiving_yards=50.0)
    _stat("BUF_receiver_c", "BUF", receiving_yards=65.0)

    save_outcomes(grade_bets(SEASON, WEEK))

    wins, losses, pushes, roi = _weekly_performance("wins, losses, pushes, roi_pct")
    assert (wins, losses, pushes) == (1, 1, 1)
    # (+0.909 - 1.0) units over the 2 bets that settled; the push risks nothing.
    assert roi == pytest.approx(-4.5455, abs=1e-4)


def test_a_regrade_without_clv_keeps_the_stored_weekly_clv(final_game):
    execute(
        "INSERT INTO weekly_performance (season, week, clv_avg, updated_at) VALUES (?, ?, ?, ?)",
        (SEASON, WEEK, 12.5, NOW.isoformat()),
    )

    save_outcomes(_graded_receiver())

    total_bets, clv_avg = _weekly_performance("total_bets, clv_avg")
    assert total_bets == 1
    assert clv_avg == pytest.approx(12.5)


# A second fixture: one bet priced at several books, graded once.
CARD_GAME = "2026_01_KC_BUF"


@pytest.fixture()
def card_database(tmp_path, monkeypatch) -> str:
    db_path = str(tmp_path / "record-outcomes.db")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", db_path)
    monkeypatch.setattr(config.database, "backend", "sqlite")
    monkeypatch.setattr(config.database, "path", db_path)
    MigrationManager(db_path).run()

    execute(
        "INSERT INTO games (game_id, season, week, home_team, away_team, kickoff_utc, game_date) "
        "VALUES (?, 2026, 1, 'BUF', 'KC', '2026-09-13T17:00:00Z', '2026-09-13')",
        (CARD_GAME,),
    )
    execute(
        "INSERT INTO nfl_roster_players (season, gsis_id, player_id, player_name, team, "
        "position, updated_at) VALUES (2026, 'G1', 'p1', 'Player One', 'KC', 'WR', "
        "'2026-09-01T00:00:00Z')"
    )
    execute(
        "INSERT INTO player_stats_enhanced (player_id, gsis_id, season, week, name, team, "
        "position, receiving_yards) VALUES ('p1', 'G1', 2026, 1, 'Player One', 'KC', 'WR', 80)"
    )
    return db_path


def _card_row(sportsbook: str, line: float, edge: float, side: str = "over") -> None:
    execute(
        """
        INSERT INTO materialized_value_view (
            season, week, player_id, event_id, team, market, sportsbook,
            line, price, side, mu, sigma, p_win, edge_percentage, expected_roi,
            kelly_fraction, stake, generated_at
        ) VALUES (2026, 1, 'p1', ?, 'KC', 'receiving_yards', ?, ?, -110, ?,
                  72.0, 10.0, 0.6, ?, 0.1, 0.02, 5.0, '2026-09-10T12:00:00Z')
        """,
        (CARD_GAME, sportsbook, line, side, edge),
    )


def test_a_bet_priced_at_several_books_is_graded_once_at_the_best_one(card_database) -> None:
    _card_row("DraftKings", 64.5, 0.08)
    _card_row("FanDuel", 63.5, 0.12)
    _card_row("Bovada", 65.5, 0.06)
    _card_row("FanDuel", 90.5, 0.09, side="under")

    outcomes = grade_bets(2026, 1)

    graded = sorted((o["side"], o["sportsbook"], o["line"]) for o in outcomes)
    assert graded == [("over", "FanDuel", 63.5), ("under", "FanDuel", 90.5)]


def test_synthetic_lines_are_never_graded(card_database) -> None:
    # SimBook lines come from the week's own stats, so their edge is circular.
    # The dashboard hides them; grading one would count a bet nobody was shown.
    _card_row("SimBook", 60.5, 0.40)
    _card_row("DraftKings", 64.5, 0.08)

    outcomes = grade_bets(2026, 1)

    assert [o["sportsbook"] for o in outcomes] == ["DraftKings"]


# ---------------------------------------------------------------------------
# settle_user_bets
# ---------------------------------------------------------------------------


def _slip(
    bet_id: str,
    player_id: str,
    *,
    side: str = "over",
    line: float = 64.5,
    stake_units: float = 1.0,
    stake_dollars: float | None = None,
) -> None:
    execute(
        "INSERT OR IGNORE INTO users (id, email, password_hash, created_at, updated_at) "
        "VALUES ('user-1', 'user@example.com', 'unused', ?, ?)",
        (NOW.isoformat(), NOW.isoformat()),
    )
    execute(
        """
        INSERT INTO user_bets (
            id, user_id, season, week, player_id, market, sportsbook, side,
            line, price, stake_units, stake_dollars, placed_at
        ) VALUES (?, 'user-1', ?, ?, ?, 'receiving_yards', 'DraftKings', ?, ?, -110, ?, ?, ?)
        """,
        (
            bet_id, SEASON, WEEK, player_id, side, line, stake_units, stake_dollars,
            NOW.isoformat(),
        ),
    )


def _settled(bet_id: str) -> tuple:
    return fetchone(
        "SELECT outcome, actual_result, profit_units, profit_dollars, graded_at IS NOT NULL "
        "FROM user_bets WHERE id = ?",
        (bet_id,),
    )


def test_a_slip_bet_settles_at_the_stake_the_user_placed(final_game):
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    _slip("won", "BUF_receiver_a", stake_units=2.0, stake_dollars=50.0)
    _slip("lost", "BUF_receiver_a", side="under", stake_units=3.0)

    assert settle_user_bets(SEASON, WEEK) == 2

    win = 100 / 110
    assert _settled("won") == ("win", 71.0, pytest.approx(2 * win), pytest.approx(50 * win), 1)
    assert _settled("lost") == ("loss", 71.0, -3.0, None, 1)


def test_a_slip_bet_stays_pending_until_its_game_is_final(final_game):
    _game(PENDING_GAME, FUTURE_KICKOFF)
    _roster("00-0000009", "KC_receiver_b", "KC")
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    _slip("later", "KC_receiver_b")

    assert settle_user_bets(SEASON, WEEK) == 0
    assert _settled("later") == (None, None, None, None, 0)


def test_a_slip_bet_on_a_player_who_sat_out_is_a_push(final_game):
    _roster("00-0000009", "BUF_inactive", "BUF")
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    _slip("sat", "BUF_inactive")

    settle_user_bets(SEASON, WEEK)

    assert _settled("sat")[:3] == ("push", None, 0.0)


def test_a_slip_bet_on_an_unknown_player_is_left_pending(final_game):
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    _slip("typo", "BUF_nobody")

    assert settle_user_bets(SEASON, WEEK) == 0


def test_settling_again_applies_a_stat_correction(final_game):
    _stat("BUF_receiver_a", "BUF", receiving_yards=71.0)
    _slip("bet", "BUF_receiver_a")
    settle_user_bets(SEASON, WEEK)

    execute("UPDATE player_stats_enhanced SET receiving_yards = 60")
    settle_user_bets(SEASON, WEEK)

    assert _settled("bet")[:3] == ("loss", 60.0, -1.0)
