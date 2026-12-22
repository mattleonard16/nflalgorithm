"""
Record Bet Outcomes - Tracks actual results and calculates P&L

This script grades bets from the materialized view against actual player stats
and updates the bet_outcomes and weekly_performance tables.

Usage:
    python scripts/record_outcomes.py --season 2025 --week 12
"""

import argparse
import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from utils.best_line import best_line_per_bet
from utils.clv import STATUS_OK, compute_clv, resolve_closing_lines
from utils.db import execute, executemany, get_backend, get_connection, read_dataframe
from utils.game_completion import classify_games
from utils.grading import (
    align_actuals_to_bets,
    calculate_profit_units,
    get_confidence_tier,
    grade_bet,
    known_bet_ids,
    settled_roi_pct,
)
from utils.live_odds import kickoffs_from_games
from utils.nfl_markets import MARKET_TO_STAT, synthesize_anytime_td
from utils.odds_quality import SYNTHETIC_SPORTSBOOK, is_synthetic_book
from utils.user_bets import grade_user_bets


def make_bet_id(
    season: int,
    week: int,
    player_id: str,
    market: str,
    sportsbook: str,
    side: str,
    line: float,
) -> str:
    """Derive a stable bet_id from the bet's natural key.

    A random UUID per grading run defeats the upsert, so re-running a week
    duplicates every row in bet_outcomes. Hashing the natural key makes
    re-grading idempotent and lets clv_weekly.bet_id join back reliably.
    """
    key = f"{season}|{week}|{player_id}|{market}|{sportsbook}|{side}|{float(line):.4f}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _load_games(season: int, week: int) -> pd.DataFrame:
    return read_dataframe(
        "SELECT game_id, home_team, away_team, kickoff_utc FROM games "
        "WHERE season = ? AND week = ?",
        params=(season, week),
    )


def _load_actuals(season: int, week: int) -> Tuple[pd.DataFrame, Set[str]]:
    """The week's stat rows keyed by bet ids, and every id tied to a real player."""
    # Load actual stats
    actuals_query = """
        SELECT
            player_id, gsis_id, season, week, name, team, position,
            rushing_yards, receiving_yards, passing_yards,
            receptions, targets, rushing_tds, receiving_tds
        FROM player_stats_enhanced
        WHERE season = ? AND week = ?
    """
    actuals = read_dataframe(actuals_query, params=(season, week))

    # Identity sources for this week. The snapshot records the id each player
    # was projected (and therefore bet) under that week; the roster is the
    # season-current id, rewritten on a trade, so it only fills gaps.
    roster = read_dataframe(
        "SELECT gsis_id, player_id FROM nfl_roster_players WHERE season = ?",
        params=(season,),
    )
    snapshots = read_dataframe(
        "SELECT season, week, gsis_id, player_id FROM nfl_player_context_snapshots "
        "WHERE season = ? AND week = ?",
        params=(season, week),
    )
    known_ids = known_bet_ids(roster, snapshots)

    if actuals.empty:
        print(f"WARNING: No actual stats found for {season} Week {week}")
    else:
        print(f"Found actual stats for {len(actuals)} players")
        # Bets and stats mint `player_id` from different spellings of the same
        # name, so matching on it alone finds nothing and grades the week as
        # pushes. Re-key the stats onto the bets' ids via nflverse's gsis_id.
        if roster.empty and snapshots.empty:
            print(
                f"WARNING: no roster or context-snapshot rows for {season} Week {week}; "
                "cannot align stat ids to bet ids, so bets will only match where the "
                "two already agree"
            )
        else:
            actuals = align_actuals_to_bets(actuals, roster, snapshots)
        actuals = synthesize_anytime_td(actuals)
    return actuals, known_ids


def grade_bets(season: int, week: int, include_unfinished: bool = False) -> List[Dict]:
    """
    Compare predictions to actuals for a given week.

    Only games that have actually finished are graded. A week runs Thursday to
    Monday, so a run before the last game would otherwise mark every unplayed
    bet as a ``push`` with zero profit, which is indistinguishable from a real
    settled push once it reaches ``bet_outcomes`` and the CLV average. Pending
    games are skipped and named in the output; re-run once they land.

    Args:
        season: NFL season year
        week: NFL week number
        include_unfinished: grade every bet regardless of game state. Only for
            backfilling a historical week whose schedule rows are incomplete.

    Returns:
        List of outcome dictionaries with bet results
    """
    print(f"Grading bets for {season} Week {week}...")

    # Load predictions/bets from materialized view
    predictions_query = """
        SELECT
            season, week, player_id, event_id, team, team_odds,
            market, sportsbook, line, price, side, mu, sigma, p_win,
            implied_prob, implied_prob_under, edge_percentage, expected_roi, kelly_fraction, stake,
            generated_at
        FROM materialized_value_view
        WHERE season = ? AND week = ?
    """
    predictions = read_dataframe(predictions_query, params=(season, week))

    if predictions.empty:
        print(f"No predictions found for {season} Week {week}")
        return []

    print(f"Found {len(predictions)} predictions")

    # SimBook lines are derived from this week's actual stats, so a bet against
    # one wins by construction. The dashboard never shows them; neither should
    # the graded record.
    synthetic = predictions["sportsbook"].map(is_synthetic_book)
    if synthetic.any():
        print(f"Skipping {int(synthetic.sum())} synthetic {SYNTHETIC_SPORTSBOOK} line(s)")
        predictions = predictions[~synthetic]
        if predictions.empty:
            print("No real sportsbook lines to grade")
            return []

    actuals, known_ids = _load_actuals(season, week)
    matched = (
        actuals["player_id"].isin(set(predictions["player_id"])).sum() if not actuals.empty else 0
    )
    print(f"Matched {matched} of {len(actuals)} stat rows to bets")

    # Screen out games that have not finished. `actuals` is empty for a game the
    # stats feed has not published yet, and an empty row set is what used to be
    # graded as a push.
    if include_unfinished:
        print("WARNING: --include-unfinished, grading bets on games that may not have finished")
    else:
        games = _load_games(season, week)
        report = classify_games(games, actuals)
        print(report.summary())
        if not report.final:
            print(f"No finished games for {season} Week {week}; nothing to grade yet")
            return []
        before = len(predictions)
        predictions = predictions[predictions["event_id"].isin(set(report.final))]
        skipped = before - len(predictions)
        if skipped:
            print(f"Skipping {skipped} bet(s) in games that have not settled")
        if predictions.empty:
            print("No bets in the finished games")
            return []

    # The card holds one row per book, so a bet priced at five books would be
    # graded five times. Grade the row the dashboard shows: the best line.
    rows = len(predictions)
    predictions = best_line_per_bet(predictions)
    print(f"Grading {len(predictions)} bet(s) at their best line ({rows} card rows)")

    # Grade each bet
    outcomes = []
    unmatched: List[str] = []

    for _, pred in predictions.iterrows():
        player_id = pred["player_id"]
        market = pred["market"]
        line = pred["line"]
        price = pred["price"]
        edge_pct = pred["edge_percentage"]

        # T0 #4: read side from view (over or under). Default to 'over' for
        # legacy rows materialized before the side column existed.
        side_val = pred.get("side") if "side" in pred.index else None
        side = side_val if isinstance(side_val, str) and side_val else "over"

        # Get stat column for this market
        stat_column = MARKET_TO_STAT.get(market)

        if not stat_column:
            print(f"WARNING: Unknown market '{market}' for player {player_id}")
            continue

        # Find actual result
        player_actuals = actuals[actuals["player_id"] == player_id]

        if player_actuals.empty and known_ids and player_id not in known_ids:
            # Nothing ties this id to a player: no stat row, no snapshot, no
            # roster entry. Usually a traded player whose bet predates the
            # roster rewrite. A push would book 0 profit as if it settled, so
            # leave it ungraded and say so; a re-run after the identity is
            # repaired grades it.
            unmatched.append(f"{player_id} {market} {pred['sportsbook']} {side}")
            continue

        if player_actuals.empty:
            # Identified player with no stat row (inactive, DNP) - push. With
            # no identity source at all the two cases cannot be told apart, so
            # this also keeps the legacy push for that case.
            actual_result = None
            result = "push"
        else:
            player_row = player_actuals.iloc[0]
            actual_result = player_row.get(stat_column)

            if pd.isna(actual_result):
                result = "push"
            else:
                result = grade_bet(actual_result, line, side)

        # Calculate profit
        profit_units = calculate_profit_units(result, price)

        # `materialized_value_view.edge_percentage` holds a fraction despite the
        # name — `materialized_value_view.py:87` clips it to [-0.5, 0.5] — while
        # `get_confidence_tier` takes a percent. Passing the fraction straight
        # through put every bet below the 3.0 floor and labelled the whole card
        # MINIMAL, including 40% edges.
        confidence_tier = get_confidence_tier(edge_pct * 100.0)

        # Create outcome record
        outcome = {
            "bet_id": make_bet_id(season, week, player_id, market, pred["sportsbook"], side, line),
            "season": season,
            "week": week,
            "event_id": pred.get("event_id"),
            "player_id": player_id,
            "player_name": (
                actuals[actuals["player_id"] == player_id]["name"].iloc[0]
                if not actuals[actuals["player_id"] == player_id].empty
                else "Unknown"
            ),
            "market": market,
            "sportsbook": pred["sportsbook"],
            "side": side,
            "line": line,
            "price": price,
            "actual_result": actual_result if not pd.isna(actual_result) else None,
            "result": result,
            "profit_units": profit_units,
            "confidence_tier": confidence_tier,
            "edge_at_placement": edge_pct,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            # Carried for CLV only — not persisted to bet_outcomes.
            "mu": pred.get("mu"),
            "sigma": pred.get("sigma"),
            # The de-vigged pair the bet was priced on. The view stores no under
            # price, so without these utils.clv finds no entry market probability
            # and every bet falls back to the model curve.
            "implied_prob": pred.get("implied_prob"),
            "implied_prob_under": pred.get("implied_prob_under"),
        }

        outcomes.append(outcome)

    print(f"Graded {len(outcomes)} bets")
    if unmatched:
        print(
            f"WARNING: {len(unmatched)} bet(s) left ungraded: their player id matches no "
            f"stat row, context snapshot or roster entry for {season} Week {week}"
        )
        for item in unmatched:
            print(f"  unmatched: {item}")

    # Print summary
    if outcomes:
        wins = sum(1 for o in outcomes if o["result"] == "win")
        losses = sum(1 for o in outcomes if o["result"] == "loss")
        pushes = sum(1 for o in outcomes if o["result"] == "push")
        total_profit = sum(o["profit_units"] for o in outcomes)

        print(f"Results: {wins} wins, {losses} losses, {pushes} pushes")
        print(f"Total profit: {total_profit:.2f} units")

    return outcomes


def compute_and_save_clv(season: int, week: int, outcomes: List[Dict]) -> Optional[float]:
    """Compute closing-line value per bet and persist it to clv_weekly.

    Closing is the last snapshot at or before kickoff when the week's games
    rows have ``kickoff_utc``. Keys with no schedule row keep ``MAX(as_of)``.

    Args:
        season: NFL season year
        week: NFL week number
        outcomes: Graded outcomes from grade_bets()

    Returns:
        Mean clv_bp across bets with a resolvable close, or None when no bet
        had enough snapshot depth. Never 0 as a stand-in for "unknown".
    """
    if not outcomes:
        return None

    odds = read_dataframe(
        """
        SELECT event_id, player_id, market, sportsbook, line, price, under_price, as_of
        FROM weekly_odds
        WHERE season = ? AND week = ?
        """,
        params=(season, week),
    )

    if odds.empty:
        print(f"No weekly_odds snapshots for {season} Week {week} — CLV unavailable")
        return None

    games = read_dataframe(
        """
        SELECT game_id, kickoff_utc
        FROM games
        WHERE season = ? AND week = ?
        """,
        params=(season, week),
    )
    closing = resolve_closing_lines(odds, kickoffs_from_games(games))
    close_by_key = {
        (row["event_id"], row["player_id"], row["market"], row["sportsbook"]): row
        for row in closing.to_dict("records")
    }

    records: List[tuple] = []
    clv_values: List[float] = []
    insufficient = 0
    closed_at = datetime.now(timezone.utc).isoformat()

    for outcome in outcomes:
        key = (
            outcome.get("event_id"),
            outcome["player_id"],
            outcome["market"],
            outcome["sportsbook"],
        )
        result = compute_clv(outcome, close_by_key.get(key))

        if result["status"] != STATUS_OK:
            insufficient += 1
            continue

        if result["clv_bp"] is not None:
            clv_values.append(result["clv_bp"])

        records.append(
            (
                outcome["bet_id"],
                result["close_line"],
                result["close_price"],
                result["clv_bp"],
                result["closed_at"] or closed_at,
            )
        )

    if insufficient:
        print(f"CLV skipped for {insufficient} bets (insufficient odds snapshots)")

    if not records:
        print("No bets had enough snapshot depth to compute CLV")
        return None

    # `INSERT OR REPLACE` is SQLite-only syntax. Same upsert semantics on the
    # same primary key, incompatible spelling.
    if get_backend() == "mysql":
        clv_sql = """
            INSERT INTO clv_weekly (
                bet_id, close_line, close_price, clv_bp, closed_at
            ) VALUES (?, ?, ?, ?, ?)
            ON DUPLICATE KEY UPDATE
                close_line=VALUES(close_line),
                close_price=VALUES(close_price),
                clv_bp=VALUES(clv_bp),
                closed_at=VALUES(closed_at)
            """
    else:
        clv_sql = """
            INSERT INTO clv_weekly (
                bet_id, close_line, close_price, clv_bp, closed_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(bet_id) DO UPDATE SET
                close_line=excluded.close_line,
                close_price=excluded.close_price,
                clv_bp=excluded.clv_bp,
                closed_at=excluded.closed_at
            """
    executemany(clv_sql, records)
    print(f"Wrote {len(records)} CLV records to clv_weekly")

    if not clv_values:
        return None

    return sum(clv_values) / len(clv_values)


def save_outcomes(outcomes: List[Dict]) -> None:
    """
    Persist outcomes to bet_outcomes table and update weekly_performance.

    Args:
        outcomes: List of outcome dictionaries from grade_bets()
    """
    if not outcomes:
        print("No outcomes to save")
        return

    print(f"Saving {len(outcomes)} outcomes to database...")

    # Cast out of numpy scalars: sqlite3 stores an unconverted np.int64 as a
    # BLOB, which silently breaks every later season/week lookup.
    season = int(outcomes[0]["season"])
    week = int(outcomes[0]["week"])

    # Insert into bet_outcomes. Re-grading a week must overwrite in place on
    # both backends; `INSERT OR REPLACE` would fail outright on MySQL.
    bet_outcomes_columns = """
        bet_id, season, week, player_id, player_name, market,
        sportsbook, side, line, price, actual_result, result,
        profit_units, confidence_tier, edge_at_placement, recorded_at
    """
    if get_backend() == "mysql":
        insert_sql = f"""
            INSERT INTO bet_outcomes ({bet_outcomes_columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON DUPLICATE KEY UPDATE
                season=VALUES(season),
                week=VALUES(week),
                player_id=VALUES(player_id),
                player_name=VALUES(player_name),
                market=VALUES(market),
                sportsbook=VALUES(sportsbook),
                side=VALUES(side),
                line=VALUES(line),
                price=VALUES(price),
                actual_result=VALUES(actual_result),
                result=VALUES(result),
                profit_units=VALUES(profit_units),
                confidence_tier=VALUES(confidence_tier),
                edge_at_placement=VALUES(edge_at_placement),
                recorded_at=VALUES(recorded_at)
            """
    else:
        insert_sql = f"""
            INSERT INTO bet_outcomes ({bet_outcomes_columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(bet_id) DO UPDATE SET
                season=excluded.season,
                week=excluded.week,
                player_id=excluded.player_id,
                player_name=excluded.player_name,
                market=excluded.market,
                sportsbook=excluded.sportsbook,
                side=excluded.side,
                line=excluded.line,
                price=excluded.price,
                actual_result=excluded.actual_result,
                result=excluded.result,
                profit_units=excluded.profit_units,
                confidence_tier=excluded.confidence_tier,
                edge_at_placement=excluded.edge_at_placement,
                recorded_at=excluded.recorded_at
            """

    outcome_tuples = [
        (
            o["bet_id"],
            o["season"],
            o["week"],
            o["player_id"],
            o["player_name"],
            o["market"],
            o["sportsbook"],
            o["side"],
            o["line"],
            o["price"],
            o["actual_result"],
            o["result"],
            o["profit_units"],
            o["confidence_tier"],
            o["edge_at_placement"],
            o["recorded_at"],
        )
        for o in outcomes
    ]

    # This run's outcomes replace the week's, as weekly_performance below already
    # does. An upsert alone kept rows a later run no longer grades, such as the
    # extra books of a bet once graded per book, and every reader counted them.
    graded_ids = {o["bet_id"] for o in outcomes}
    with get_connection() as conn:
        existing = read_dataframe(
            "SELECT bet_id FROM bet_outcomes WHERE season = ? AND week = ?",
            params=(season, week),
            conn=conn,
        )
        stale = [(bet_id,) for bet_id in existing["bet_id"] if bet_id not in graded_ids]
        if stale:
            executemany("DELETE FROM clv_weekly WHERE bet_id = ?", stale, conn=conn)
            executemany("DELETE FROM bet_outcomes WHERE bet_id = ?", stale, conn=conn)
        executemany(insert_sql, outcome_tuples, conn=conn)
        conn.commit()
    if stale:
        print(f"Removed {len(stale)} outcomes from an earlier grading of this week")
    print(f"Inserted {len(outcome_tuples)} outcomes into bet_outcomes")

    # Aggregate weekly performance
    df = pd.DataFrame(outcomes)

    total_bets = len(outcomes)
    wins = len(df[df["result"] == "win"])
    losses = len(df[df["result"] == "loss"])
    pushes = len(df[df["result"] == "push"])
    profit_units = float(df["profit_units"].sum())

    roi_pct = settled_roi_pct(wins, losses, profit_units)

    avg_edge = float(df["edge_at_placement"].mean())

    # Best/worst bets (by profit)
    best_bet_row = df.loc[df["profit_units"].idxmax()] if not df.empty else None
    worst_bet_row = df.loc[df["profit_units"].idxmin()] if not df.empty else None

    best_bet = (
        f"{best_bet_row['player_name']} {best_bet_row['market']} {best_bet_row['side']} {best_bet_row['line']}"
        if best_bet_row is not None
        else None
    )
    worst_bet = (
        f"{worst_bet_row['player_name']} {worst_bet_row['market']} {worst_bet_row['side']} {worst_bet_row['line']}"
        if worst_bet_row is not None
        else None
    )

    # CLV (Closing Line Value) against the closing snapshot, in basis points.
    clv_avg = compute_and_save_clv(season, week, outcomes)

    # weekly_performance.clv_avg is NOT NULL DEFAULT 0: binding an explicit
    # None works on SQLite but fails on MySQL, so omit the column entirely when
    # CLV is unknown and let the column default stand.
    clv_columns = "clv_avg," if clv_avg is not None else ""
    clv_placeholder = "?," if clv_avg is not None else ""
    # Updated columns exclude the (season, week) PK. clv_avg is only refreshed
    # when it was computed, so a re-grade that loses CLV keeps the prior value
    # rather than resetting it to the column default.
    perf_updates = [
        "total_bets",
        "wins",
        "losses",
        "pushes",
        "profit_units",
        "roi_pct",
        "avg_edge",
        "best_bet",
        "worst_bet",
        "updated_at",
    ]
    if clv_avg is not None:
        perf_updates.append("clv_avg")
    if get_backend() == "mysql":
        perf_assignments = ", ".join(f"{col}=VALUES({col})" for col in perf_updates)
        conflict_clause = f"ON DUPLICATE KEY UPDATE {perf_assignments}"
    else:
        perf_assignments = ", ".join(f"{col}=excluded.{col}" for col in perf_updates)
        conflict_clause = f"ON CONFLICT(season, week) DO UPDATE SET {perf_assignments}"
    perf_sql = f"""
        INSERT INTO weekly_performance (
            season, week, total_bets, wins, losses, pushes,
            profit_units, roi_pct, avg_edge, {clv_columns}
            best_bet, worst_bet, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, {clv_placeholder} ?, ?, ?
        )
        {conflict_clause}
    """

    perf_params: List[object] = [
        season,
        week,
        total_bets,
        wins,
        losses,
        pushes,
        profit_units,
        roi_pct,
        avg_edge,
    ]
    if clv_avg is not None:
        perf_params.append(clv_avg)
    perf_params.extend([best_bet, worst_bet, datetime.now(timezone.utc).isoformat()])

    execute(perf_sql, tuple(perf_params))

    print(f"Updated weekly_performance for {season} Week {week}")
    print(f"  Total bets: {total_bets}")
    print(f"  Record: {wins}-{losses}-{pushes}")
    print(f"  Profit: {profit_units:.2f} units")
    print(f"  ROI: {roi_pct:.2f}%")
    # edge_at_placement is a fraction (see grade_bets); print it as a percent.
    print(f"  Avg edge: {avg_edge * 100:.1f}%")
    print(f"  Avg CLV: {f'{clv_avg:.1f} bp' if clv_avg is not None else 'unavailable'}")


def settle_user_bets(season: int, week: int) -> int:
    """Grade the bets users placed this week and return how many settled.

    Bets in unfinished games stay pending for the next run. Bets that already
    settled are graded again, so a stat correction reaches them too.
    """
    bets = read_dataframe(
        "SELECT id, player_id, market, side, line, price, stake_units, stake_dollars "
        "FROM user_bets WHERE season = ? AND week = ?",
        params=(season, week),
    )
    if bets.empty:
        return 0

    actuals, known_ids = _load_actuals(season, week)
    games = _load_games(season, week)
    final = games[games["game_id"].isin(classify_games(games, actuals).final)]
    settled = grade_user_bets(
        bets,
        actuals,
        final_teams={*final["home_team"], *final["away_team"]},
        known_ids=known_ids,
    )
    graded_at = datetime.now(timezone.utc).isoformat()
    executemany(
        "UPDATE user_bets SET actual_result = ?, outcome = ?, profit_units = ?, "
        "profit_dollars = ?, graded_at = ? WHERE id = ?",
        [
            (
                bet["actual_result"],
                bet["outcome"],
                bet["profit_units"],
                bet["profit_dollars"],
                graded_at,
                bet["id"],
            )
            for bet in settled
        ],
    )
    print(f"Settled {len(settled)} of {len(bets)} user bet(s) for {season} Week {week}")
    return len(settled)


def main():
    """CLI entry point for recording bet outcomes."""
    parser = argparse.ArgumentParser(
        description="Record bet outcomes by comparing predictions to actuals"
    )
    parser.add_argument("--season", type=int, required=True, help="NFL season year (e.g., 2025)")
    parser.add_argument("--week", type=int, required=True, help="NFL week number (e.g., 13)")
    parser.add_argument(
        "--include-unfinished",
        action="store_true",
        help=(
            "Grade bets in games that have not finished. Records a push for any "
            "player with no stats row, so use it only to backfill a historical "
            "week whose schedule rows are incomplete."
        ),
    )

    args = parser.parse_args()

    try:
        # Grade bets
        outcomes = grade_bets(args.season, args.week, include_unfinished=args.include_unfinished)

        # Save outcomes
        if outcomes:
            save_outcomes(outcomes)
            print(f"\nSuccessfully recorded outcomes for {args.season} Week {args.week}")
        else:
            print(f"\nNo outcomes to record for {args.season} Week {args.week}")

        # Outside the branch above: a slip can hold bets the card no longer does.
        settle_user_bets(args.season, args.week)

    except Exception as e:
        print(f"Error recording outcomes: {e}")
        raise


if __name__ == "__main__":
    main()
