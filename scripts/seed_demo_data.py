"""Build a demo database that fills every dashboard page. No API key, no network.

Only the inputs are invented: a schedule, box scores, projections, and book
quotes. The card, agent votes, grades, and CLV come from running the real
pipeline over them, so a schema change breaks this script in CI instead of
silently leaving the demo broken.

Players are fictional so nobody mistakes a demo pick for a real one. Dates are
relative to today: seven graded weeks, then one upcoming week.

    make demo        # build demo.db
    make demo-up     # open it in the dashboard
"""

from __future__ import annotations

import argparse
import contextlib
import io
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from schema_migrations import MigrationManager
from utils.db import executemany, fetchone, get_connection

DEMO_VERSION = "demo_v2"
SEED = 42
SPORTSBOOKS = ("DraftKings", "FanDuel", "BetMGM", "Caesars")
UPCOMING_WEEK = 8
# How far the model and the books each miss a player's true mean, in spreads.
# The model is no sharper than the books: a demo that wins 65% would mislead.
MODEL_MISS = 0.30
BOOK_MISS = 0.12
NBA_GRADED_DAYS = 10

NFL_TEAMS = ("BUF", "KC", "PHI", "DAL", "SF", "DET", "BAL", "CIN")
NFL_SLOTS = ("QB", "RB", "WR", "WR", "TE")
NBA_TEAMS = ("BOS", "DEN", "MIL", "OKC", "PHX", "NYK")
NBA_PLAYERS_PER_TEAM = 5

FIRST_NAMES = (
    "Avery", "Blake", "Cameron", "Dakota", "Ellis", "Finley", "Harper", "Jordan",
    "Kendall", "Logan", "Morgan", "Parker", "Quinn", "Reese", "Sawyer", "Tatum",
)
LAST_NAMES = (
    "Ashford", "Bellamy", "Calloway", "Devereaux", "Eastwick", "Fairbanks", "Granger",
    "Holloway", "Ingram", "Kingsley", "Lockhart", "Merriweather", "Northcott", "Prescott",
    "Ravenel", "Stanhope",
)  # fmt: skip

# (mean, week-to-week spread) per position and market.
NFL_MARKETS: dict[str, dict[str, tuple[float, float]]] = {
    "QB": {"passing_yards": (245.0, 58.0), "rushing_yards": (24.0, 14.0)},
    "RB": {"rushing_yards": (66.0, 25.0), "receiving_yards": (24.0, 14.0), "receptions": (3.2, 1.6)},
    "WR": {"receiving_yards": (62.0, 27.0), "receptions": (5.1, 2.0)},
    "TE": {"receiving_yards": (43.0, 20.0), "receptions": (4.0, 1.8)},
}
NBA_MARKETS: dict[str, tuple[float, float]] = {
    "pts": (19.0, 6.0),
    "reb": (6.5, 2.4),
    "ast": (4.8, 1.9),
    "fg3m": (2.1, 1.2),
}


@dataclass(frozen=True)
class Player:
    player_id: Any
    name: str
    team: str
    position: str
    gsis_id: str
    depth_rank: int
    means: dict[str, float]


def _names(rng: random.Random, count: int) -> list[str]:
    pairs = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    return rng.sample(pairs, count)


def _insert(conn: Any, table: str, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    columns = list(rows[0])
    executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
        [tuple(row[column] for column in columns) for row in rows],
        conn=conn,
    )


def _pairings(teams: tuple[str, ...], round_index: int) -> list[tuple[str, str]]:
    """Round-robin (away, home) pairs, so every team plays once per round."""
    rest = list(teams[1:])
    shift = round_index % len(rest)
    order = [teams[0], *rest[shift:], *rest[:shift]]
    pairs = list(zip(order[: len(order) // 2], reversed(order[len(order) // 2 :])))
    return [pair if round_index % 2 else pair[::-1] for pair in pairs]


def _half(value: float) -> float:
    """Round to the half-point a book would hang, so a bet cannot push."""
    return max(0.5, int(value) + 0.5)


def _two_sided_price(rng: random.Random) -> tuple[int, int]:
    return rng.choice([(-110, -110), (-115, -105), (-105, -115), (-120, 100), (100, -120)])


def _nfl_players(rng: random.Random) -> list[Player]:
    names = iter(_names(rng, len(NFL_TEAMS) * len(NFL_SLOTS)))
    players = []
    for team in NFL_TEAMS:
        for slot in NFL_SLOTS:
            name = next(names)
            players.append(
                Player(
                    player_id=f"{team}_{name.lower().replace(' ', '_')}",
                    name=name,
                    team=team,
                    position=slot,
                    gsis_id=f"DEMO-{len(players):04d}",
                    depth_rank=1 + sum(p.team == team and p.position == slot for p in players),
                    means={
                        market: mean * rng.uniform(0.75, 1.25)
                        for market, (mean, _) in NFL_MARKETS[slot].items()
                    },
                )
            )
    return players


def seed_nfl_inputs(
    conn: Any, rng: random.Random, now: datetime
) -> tuple[int, list[dict[str, Any]]]:
    """Insert the schedule, rosters, box scores, projections, and opening odds.

    Returns the season and the closing quotes. The caller stores those only
    after the card is built, or every bet would be placed at its own close and
    CLV would read zero.
    """
    upcoming = now.replace(hour=18, minute=0, second=0, microsecond=0) + timedelta(days=3)
    season = upcoming.year if upcoming.month >= 3 else upcoming.year - 1
    players = _nfl_players(rng)
    stamp = now.isoformat()

    games, stats, projections, odds, closing, context = [], [], [], [], [], []
    for week in range(1, UPCOMING_WEEK + 1):
        kickoff = upcoming - timedelta(weeks=UPCOMING_WEEK - week)
        opponents: dict[str, tuple[str, str]] = {}
        for away, home in _pairings(NFL_TEAMS, week):
            game_id = f"{season}_{week:02d}_{away}_{home}"
            opponents[away] = (home, game_id)
            opponents[home] = (away, game_id)
            games.append(
                {
                    "game_id": game_id,
                    "season": season,
                    "week": week,
                    "home_team": home,
                    "away_team": away,
                    "kickoff_utc": kickoff.isoformat(),
                    "game_date": kickoff.date().isoformat(),
                    "spread_line": rng.choice([-6.5, -3.0, -1.5, 2.5, 3.5, 7.0]),
                    "total_line": rng.choice([41.5, 44.5, 47.0, 49.5]),
                    "created_at": stamp,
                }
            )
        for player in players:
            opponent, game_id = opponents[player.team]
            context.append(
                {
                    "season": season,
                    "week": week,
                    "gsis_id": player.gsis_id,
                    "player_id": player.player_id,
                    "team": player.team,
                    "position": player.position,
                    "roster_status": "ACT",
                    "depth_position": player.position,
                    "depth_rank": player.depth_rank,
                    "is_starter": 1,
                    "expected_snap_percentage": 75.0,
                    "expected_rushing_attempts": player.means.get("rushing_yards", 0) / 4.4,
                    "expected_targets": player.means.get("receptions", 0) * 1.5,
                    "expected_passing_attempts": player.means.get("passing_yards", 0) / 7.2,
                    "prior_source": "demo",
                    "captured_at": (kickoff - timedelta(days=2)).isoformat(),
                }
            )
            box: dict[str, float] = {}
            for market, mean in player.means.items():
                spread = NFL_MARKETS[player.position][market][1]
                counted = market == "receptions"
                box[market] = round(max(0.0, rng.gauss(mean, spread)), 0)
                mu = max(0.8, rng.gauss(mean, spread * MODEL_MISS))
                projections.append(
                    {
                        "season": season,
                        "week": week,
                        "player_id": player.player_id,
                        "team": player.team,
                        "opponent": opponent,
                        "market": market,
                        "mu": round(mu, 2),
                        "sigma": round(spread * rng.uniform(0.95, 1.1), 2),
                        "model_version": DEMO_VERSION,
                        "featureset_hash": "demo",
                        "generated_at": (kickoff - timedelta(days=2)).isoformat(),
                        "volatility_score": round(rng.uniform(5, 45), 1),
                    }
                )
                opening = rng.gauss(mean, spread * BOOK_MISS)
                for book in SPORTSBOOKS:
                    if rng.random() < 0.25:
                        continue  # Not every book posts every prop.
                    price, under_price = _two_sided_price(rng)
                    open_line = _half(opening + rng.gauss(0, 0.3 if counted else 1.5))
                    # The close drifts back toward the player's true mean.
                    close_line = _half(open_line + (mean - open_line) * rng.uniform(0.0, 0.7))
                    quote = {
                        "event_id": game_id,
                        "season": season,
                        "week": week,
                        "player_id": player.player_id,
                        "market": market,
                        "sportsbook": book,
                        "line": open_line,
                        "price": price,
                        "under_price": under_price,
                        "as_of": min(kickoff - timedelta(hours=60), now).isoformat(),
                    }
                    odds.append(quote)
                    if kickoff < now:
                        closed_at = (kickoff - timedelta(hours=1)).isoformat()
                        closing.append({**quote, "line": close_line, "as_of": closed_at})
            if kickoff < now:
                stats.append(
                    {
                        "player_id": player.player_id,
                        "gsis_id": player.gsis_id,
                        "season": season,
                        "week": week,
                        "name": player.name,
                        "team": player.team,
                        "position": player.position,
                        "games_played": 1,
                        "snap_percentage": round(rng.uniform(55, 95), 1),
                        "passing_yards": box.get("passing_yards", 0),
                        "rushing_yards": box.get("rushing_yards", 0),
                        "receiving_yards": box.get("receiving_yards", 0),
                        "receptions": box.get("receptions", 0),
                        "targets": round(box.get("receptions", 0) * 1.5),
                    }
                )

    _insert(conn, "games", games)
    _insert(conn, "player_stats_enhanced", stats)
    _insert(conn, "nfl_player_context_snapshots", context)
    _insert(conn, "weekly_projections", projections)
    _insert(conn, "weekly_odds", odds)
    _insert(
        conn,
        "nfl_roster_players",
        (
            {
                "season": season,
                "gsis_id": player.gsis_id,
                "player_id": player.player_id,
                "player_name": player.name,
                "team": player.team,
                "position": player.position,
                "roster_week": UPCOMING_WEEK,
                "updated_at": stamp,
            }
            for player in players
        ),
    )
    _insert(
        conn,
        "player_dim",
        (
            {
                "player_id": player.player_id,
                "gsis_id": player.gsis_id,
                "player_name": player.name,
                "position": player.position,
                "team": player.team,
                "last_season": season,
                "last_week": UPCOMING_WEEK - 1,
                "updated_at": stamp,
            }
            for player in players
        ),
    )
    _insert(
        conn,
        "feed_freshness",
        (
            {"feed": feed, "season": season, "week": UPCOMING_WEEK, "as_of": stamp}
            for feed in ("nfl_stats", "odds", "projections")
        ),
    )
    _insert(
        conn,
        "pipeline_runs",
        [
            {
                "run_id": "demo-run",
                "season": season,
                "week": UPCOMING_WEEK,
                "status": "completed",
                "stages_requested": 6,
                "stages_completed": 6,
                "started_at": (now - timedelta(minutes=4)).isoformat(),
                "finished_at": stamp,
                "source": "demo",
                "updated_at": stamp,
            }
        ],
    )
    return season, closing


def run_nfl_pipeline(season: int, closing: list[dict[str, Any]]) -> None:
    """Rank, vote on, and grade the seeded weeks with the production code."""
    from agents.coordinator import run_all_agents
    from materialized_value_view import materialize_week
    from scripts.backfill_line_accuracy import build_season_accuracy, persist_results
    from scripts.record_outcomes import grade_bets, save_outcomes

    for week in range(1, UPCOMING_WEEK + 1):
        materialize_week(season, week)
    with get_connection() as conn:
        _insert(conn, "weekly_odds", closing)
        conn.commit()
    for week in range(1, UPCOMING_WEEK):
        save_outcomes(grade_bets(season, week))
    persist_results(build_season_accuracy([season]))
    run_all_agents(season, UPCOMING_WEEK)


def seed_nba_inputs(conn: Any, rng: random.Random, now: datetime) -> tuple[int, list[str]]:
    today = now.date()
    season = today.year if today.month >= 10 else today.year - 1
    names = iter(_names(rng, len(NBA_TEAMS) * NBA_PLAYERS_PER_TEAM))
    players = [
        Player(
            player_id=9_000_001 + index,
            name=next(names),
            team=team,
            position="G",
            gsis_id="",
            depth_rank=1,
            means={
                market: mean * rng.uniform(0.6, 1.4) for market, (mean, _) in NBA_MARKETS.items()
            },
        )
        for index, team in enumerate(team for team in NBA_TEAMS for _ in range(NBA_PLAYERS_PER_TEAM))
    ]

    logs, projections, odds, dates = [], [], [], []
    for offset in range(NBA_GRADED_DAYS, -1, -1):
        day = today - timedelta(days=offset)
        game_date = day.isoformat()
        dates.append(game_date)
        venue: dict[str, tuple[str, str]] = {}
        for away, home in _pairings(NBA_TEAMS, offset):
            game_id = f"DEMO{day:%Y%m%d}{away}{home}"
            venue[away] = (game_id, f"{away} @ {home}")
            venue[home] = (game_id, f"{home} vs. {away}")
        for player in players:
            game_id, matchup = venue[player.team]
            box = {}
            for market, mean in player.means.items():
                spread = NBA_MARKETS[market][1]
                box[market] = int(round(max(0.0, rng.gauss(mean, spread))))
                projections.append(
                    {
                        "player_id": player.player_id,
                        "player_name": player.name,
                        "team": player.team,
                        "season": season,
                        "game_date": game_date,
                        "game_id": game_id,
                        "market": market,
                        "projected_value": round(max(0.3, rng.gauss(mean, spread * MODEL_MISS)), 2),
                        "confidence": round(rng.uniform(0.6, 0.92), 2),
                        "sigma": round(spread * rng.uniform(0.95, 1.1), 2),
                        "volatility_score": round(rng.uniform(5, 45), 1),
                        "predicted_minutes": round(rng.uniform(27, 37), 1),
                    }
                )
                opening = rng.gauss(mean, spread * BOOK_MISS)
                for book in SPORTSBOOKS:
                    if rng.random() < 0.3:
                        continue
                    over_price, under_price = _two_sided_price(rng)
                    odds.append(
                        {
                            "event_id": game_id,
                            "season": season,
                            "game_date": game_date,
                            "player_id": player.player_id,
                            "player_name": player.name,
                            "team": player.team,
                            "market": market,
                            "sportsbook": book,
                            "line": _half(opening + rng.gauss(0, 0.3)),
                            "over_price": over_price,
                            "under_price": under_price,
                            "as_of": f"{game_date}T15:00:00+00:00",
                        }
                    )
            if offset:
                logs.append(
                    {
                        "player_id": player.player_id,
                        "player_name": player.name,
                        "team_abbreviation": player.team,
                        "season": season,
                        "game_id": game_id,
                        "game_date": game_date,
                        "matchup": matchup,
                        "min": round(rng.uniform(26, 38), 1),
                        **box,
                    }
                )
    _insert(conn, "nba_player_game_logs", logs)
    _insert(conn, "nba_projections", projections)
    _insert(conn, "nba_odds", odds)
    return season, dates


def run_nba_pipeline(season: int, dates: list[str]) -> None:
    from agents.nba_coordinator import run_nba_agents
    from nba_risk_manager import run_risk_check
    from nba_value_engine import materialize_nba_value
    from scripts.record_nba_outcomes import (
        compute_nba_line_accuracy,
        grade_nba_bets,
        save_nba_outcomes,
    )

    for game_date in dates:
        materialize_nba_value(game_date, season)
        if game_date != dates[-1]:
            save_nba_outcomes(grade_nba_bets(game_date))
            compute_nba_line_accuracy(game_date)
    run_risk_check(dates[-1])
    run_nba_agents(dates[-1])


def refuse_real_database() -> None:
    """Stop before writing invented rows next to real ones."""
    path = Path(config.database.path)
    if config.database.backend != "sqlite":
        raise SystemExit("Demo data only goes into SQLite. Run `make demo`.")
    for table in ("player_stats_enhanced", "weekly_projections", "nba_player_game_logs", "users"):
        if fetchone(f"SELECT 1 FROM {table} LIMIT 1"):
            raise SystemExit(
                f"{path} already has rows in {table}, so nothing was written. Demo data needs an "
                "empty database. Run `make demo`, which rebuilds demo.db and leaves yours alone."
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the demo database")
    parser.add_argument("--verbose", action="store_true", help="Show the pipeline's own output")
    args = parser.parse_args(argv)

    rng = random.Random(SEED)
    now = datetime.now(timezone.utc)
    sink = contextlib.nullcontext() if args.verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        MigrationManager(Path(config.database.path)).run()
        refuse_real_database()
        with get_connection() as conn:
            season, closing = seed_nfl_inputs(conn, rng, now)
            nba_season, dates = seed_nba_inputs(conn, rng, now)
            conn.commit()
        run_nfl_pipeline(season, closing)
        run_nba_pipeline(nba_season, dates)

    def count(table: str) -> int:
        row = fetchone(f"SELECT COUNT(*) FROM {table}")
        return int(row[0]) if row else 0

    print(f"Demo database ready: {config.database.path}")
    print(
        f"  NFL {season} weeks 1-{UPCOMING_WEEK}: {count('materialized_value_view')} card rows, "
        f"{count('bet_outcomes')} graded bets"
    )
    print(
        f"  NBA {dates[0]} to {dates[-1]}: {count('nba_materialized_value_view')} card rows, "
        f"{count('nba_bet_outcomes')} graded bets"
    )


if __name__ == "__main__":
    main()
