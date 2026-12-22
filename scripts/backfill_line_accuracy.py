"""Historical line accuracy backfill for NFL value engine.

Cross-references closing lines from weekly_odds with actual player stats
from player_stats_enhanced and projected deltas from weekly_projections.
Quantifies where the model historically beats closing lines.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import config
from utils.clv import resolve_closing_lines
from utils.db import executemany, get_connection, read_dataframe
from utils.live_odds import kickoffs_from_games
from utils.nfl_markets import DATABASE_STAT_COLUMNS, melt_actuals
from utils.odds_quality import describe_excluded, filter_gradeable_odds

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill historical line accuracy analysis")
    parser.add_argument(
        "--seasons",
        type=str,
        default="2024,2025",
        help="Comma-separated seasons to analyze",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        help="Persist results to line_accuracy_history table",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for JSON report output",
    )
    return parser.parse_args()


# One book's quote on one player prop in one week.
_LINE_KEY = ["season", "week", "player_id", "market", "sportsbook"]


def _load_gradeable_snapshots(seasons: List[int]) -> pd.DataFrame:
    """Every gradeable odds snapshot for ``seasons``, with ``as_of`` parsed.

    Screened through ``filter_gradeable_odds``: ``SimBook`` lines are derived
    from the realized outcome, so a hit rate measured against them is
    circular, and an unjoinable ``event_id`` cannot be tied to a game. A
    ``_as_of_ts`` column holds the parsed timestamp so opening and closing are
    picked chronologically rather than by TEXT comparison, which misorders
    mixed UTC offsets (the same rule ``utils/clv.py`` applies). Rows whose
    ``as_of`` does not parse are dropped with a warning rather than failing
    the whole backfill.
    """
    placeholders = ",".join("?" for _ in seasons)
    query = f"""
    SELECT season, week, event_id, player_id, market, sportsbook,
           line, price, as_of
    FROM weekly_odds
    WHERE season IN ({placeholders})
    """
    odds = read_dataframe(query, params=tuple(seasons))
    if odds.empty:
        return odds

    excluded = describe_excluded(odds)
    odds = filter_gradeable_odds(odds)
    if excluded["gradeable"] < excluded["total"]:
        logger.info("Screened odds snapshots out of line accuracy: %s", excluded)

    odds["_as_of_ts"] = pd.to_datetime(odds["as_of"], errors="coerce", utc=True, format="mixed")
    unparsed = int(odds["_as_of_ts"].isna().sum())
    if unparsed:
        logger.warning("Dropping %d odds snapshots with unparseable as_of", unparsed)
        odds = odds[odds["_as_of_ts"].notna()]
    return odds


def _load_kickoffs(seasons: List[int]) -> pd.DataFrame:
    """Kickoff per game, or an empty frame when no schedule is available.

    An empty frame makes ``resolve_closing_lines`` fall back to the latest
    snapshot, which is the pre-kickoff-cut behavior; a missing schedule must
    not drop the whole backfill.
    """
    placeholders = ",".join("?" for _ in seasons)
    try:
        games = read_dataframe(
            f"SELECT game_id, kickoff_utc FROM games WHERE season IN ({placeholders})",
            params=tuple(seasons),
        )
    except Exception as e:
        logger.warning("No kickoff schedule, closing lines are not kickoff-cut: %s", e)
        return pd.DataFrame(columns=["event_id", "kickoff_utc"])
    return kickoffs_from_games(games)


def load_closing_lines(seasons: List[int]) -> pd.DataFrame:
    """Load the last pre-kickoff gradeable snapshot per player/market/sportsbook/week.

    Delegates to ``resolve_closing_lines`` so the closing definition matches CLV:
    a post-kickoff in-game quote is never the close.
    """
    try:
        odds = _load_gradeable_snapshots(seasons)
        if odds.empty:
            return pd.DataFrame()
        closing = resolve_closing_lines(
            odds.drop(columns="_as_of_ts"), _load_kickoffs(seasons)
        )
    except Exception as e:
        logger.error("Failed to load closing lines: %s", e)
        return pd.DataFrame()
    if closing.empty:
        return pd.DataFrame()

    # SNAPSHOT_KEY is per event; this report keys by season/week, so attach them.
    weeks = odds[["event_id", "season", "week"]].drop_duplicates("event_id")
    closing = closing.merge(weeks, on="event_id", how="left")
    closing["_ts"] = pd.to_datetime(closing["closed_at"], utc=True, format="mixed")
    closing = closing.sort_values("_ts").drop_duplicates(_LINE_KEY, keep="last")
    closing = closing.rename(
        columns={"close_line": "line", "close_price": "price", "closed_at": "as_of"}
    )
    return (
        closing[[*_LINE_KEY, "line", "price", "as_of"]]
        .sort_values(["season", "week", "player_id"])
        .reset_index(drop=True)
    )


def load_opening_lines(seasons: List[int]) -> pd.DataFrame:
    """Load the earliest (opening) gradeable snapshot per player/market/sportsbook/week.

    Ordered by parsed timestamp: as_of text is not chronological across
    differing UTC offsets or fractional-second widths.
    """
    try:
        odds = _load_gradeable_snapshots(seasons)
    except Exception as e:
        logger.error("Failed to load opening lines: %s", e)
        return pd.DataFrame()
    if odds.empty:
        return pd.DataFrame()
    earliest = odds.sort_values("_as_of_ts").drop_duplicates(_LINE_KEY, keep="first")
    return (
        earliest.rename(columns={"line": "open_line", "as_of": "open_as_of"})[
            [*_LINE_KEY, "open_line", "open_as_of"]
        ]
        .sort_values(["season", "week", "player_id"])
        .reset_index(drop=True)
    )


def load_actual_stats(seasons: List[int]) -> pd.DataFrame:
    """Load actual player stats for comparison with lines."""
    placeholders = ",".join("?" for _ in seasons)
    stat_columns = ", ".join(DATABASE_STAT_COLUMNS)
    query = f"""
    SELECT player_id, season, week, {stat_columns}
    FROM player_stats_enhanced
    WHERE season IN ({placeholders})
    ORDER BY season, week, player_id
    """
    try:
        df = read_dataframe(query, params=tuple(seasons))
        return df
    except Exception as e:
        logger.error("Failed to load actual stats: %s", e)
        return pd.DataFrame()


def load_projections(seasons: List[int]) -> pd.DataFrame:
    """Load model projections for comparison."""
    placeholders = ",".join("?" for _ in seasons)
    query = f"""
    SELECT season, week, player_id, market, mu, sigma
    FROM weekly_projections
    WHERE season IN ({placeholders})
    ORDER BY season, week, player_id
    """
    try:
        return read_dataframe(query, params=tuple(seasons))
    except Exception as e:
        logger.error("Failed to load projections: %s", e)
        return pd.DataFrame()


def build_accuracy_dataset(
    closing: pd.DataFrame,
    opening: pd.DataFrame,
    actuals: pd.DataFrame,
    projections: pd.DataFrame,
) -> pd.DataFrame:
    """Join closing lines, opening lines, actuals, and projections."""
    if closing.empty or actuals.empty:
        return pd.DataFrame()

    melted = melt_actuals(actuals)
    if melted.empty:
        return pd.DataFrame()

    join_keys = ["season", "week", "player_id", "market"]

    merged = closing.merge(melted, on=join_keys, how="inner")

    if not projections.empty:
        merged = merged.merge(
            projections[["season", "week", "player_id", "market", "mu", "sigma"]],
            on=join_keys,
            how="left",
        )
    else:
        merged["mu"] = np.nan
        merged["sigma"] = np.nan

    if not opening.empty:
        open_keys = ["season", "week", "player_id", "market", "sportsbook"]
        merged = merged.merge(
            opening[["season", "week", "player_id", "market", "sportsbook", "open_line"]],
            on=open_keys,
            how="left",
        )
    else:
        merged["open_line"] = np.nan

    return merged


def compute_hit_rate_by_market(df: pd.DataFrame) -> Dict[str, Dict]:
    """Calculate hit rate for over bets by market type."""
    results = {}
    for market in df["market"].unique():
        subset = df[df["market"] == market]
        if subset.empty:
            continue
        over_hits = (subset["actual"] > subset["line"]).sum()
        total = len(subset)
        results[market] = {
            "total_lines": int(total),
            "over_hits": int(over_hits),
            "hit_rate": round(float(over_hits / total), 4) if total > 0 else 0.0,
        }
    return results


def compute_delta_vs_closing(df: pd.DataFrame) -> Dict[str, Dict]:
    """Average delta between projected mu and closing line by market."""
    results = {}
    proj_rows = df.dropna(subset=["mu"])
    for market in proj_rows["market"].unique():
        subset = proj_rows[proj_rows["market"] == market]
        if subset.empty:
            continue
        deltas = subset["mu"] - subset["line"]
        results[market] = {
            "count": int(len(subset)),
            "avg_delta": round(float(deltas.mean()), 3),
            "median_delta": round(float(deltas.median()), 3),
            "std_delta": round(float(deltas.std()), 3),
            "pct_model_higher": round(float((deltas > 0).mean()), 4),
        }
    return results


def compute_edge_decay(df: pd.DataFrame) -> Dict[str, Dict]:
    """Analyze edge decay from opening to closing lines."""
    rows_with_open = df.dropna(subset=["open_line", "mu"])
    results = {}
    for market in rows_with_open["market"].unique():
        subset = rows_with_open[rows_with_open["market"] == market]
        if subset.empty:
            continue
        open_delta = subset["mu"] - subset["open_line"]
        close_delta = subset["mu"] - subset["line"]
        decay = open_delta - close_delta
        results[market] = {
            "count": int(len(subset)),
            "avg_open_delta": round(float(open_delta.mean()), 3),
            "avg_close_delta": round(float(close_delta.mean()), 3),
            "avg_decay": round(float(decay.mean()), 3),
            "decay_pct": round(
                float(decay.mean() / open_delta.mean()) if open_delta.mean() != 0 else 0.0, 4
            ),
        }
    return results


def compute_season_type_accuracy(df: pd.DataFrame) -> Dict[str, Dict]:
    """Compare accuracy between regular season (weeks 1-18) and playoffs (weeks 19+)."""
    results = {}
    regular = df[df["week"] <= 18]
    playoff = df[df["week"] > 18]

    for label, subset in [("regular_season", regular), ("playoffs", playoff)]:
        if subset.empty:
            results[label] = {
                "count": 0,
                "over_hit_rate": 0.0,
                "avg_abs_error_vs_line": 0.0,
            }
            continue
        over_hits = (subset["actual"] > subset["line"]).mean()
        abs_error = (subset["actual"] - subset["line"]).abs().mean()
        results[label] = {
            "count": int(len(subset)),
            "over_hit_rate": round(float(over_hits), 4),
            "avg_abs_error_vs_line": round(float(abs_error), 3),
        }

    proj_rows = df.dropna(subset=["mu"])
    for label, subset in [
        ("regular_season", proj_rows[proj_rows["week"] <= 18]),
        ("playoffs", proj_rows[proj_rows["week"] > 18]),
    ]:
        if subset.empty:
            results[label]["model_mae_vs_actual"] = 0.0
            results[label]["model_beat_line_rate"] = 0.0
            continue
        model_error = (subset["mu"] - subset["actual"]).abs().mean()
        line_error = (subset["line"] - subset["actual"]).abs().mean()
        results[label]["model_mae_vs_actual"] = round(float(model_error), 3)
        results[label]["line_mae_vs_actual"] = round(float(line_error), 3)
        results[label]["model_beat_line_rate"] = round(
            float(
                (
                    (subset["mu"] - subset["actual"]).abs()
                    < (subset["line"] - subset["actual"]).abs()
                ).mean()
            ),
            4,
        )

    return results


def build_report(
    hit_rates: Dict,
    deltas: Dict,
    edge_decay: Dict,
    season_type: Dict,
    total_records: int,
) -> Dict:
    """Assemble structured report from computed analyses."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_records_analyzed": total_records,
        "hit_rate_by_market": hit_rates,
        "avg_delta_vs_closing_line": deltas,
        "edge_decay_analysis": edge_decay,
        "season_type_accuracy": season_type,
    }


def persist_results(df: pd.DataFrame) -> int:
    """Replace the seasons in ``df`` in line_accuracy_history and keep the rest."""
    if df.empty:
        return 0

    persist_df = df[
        ["season", "week", "player_id", "market", "sportsbook", "line", "actual"]
    ].copy()
    persist_df["mu"] = df.get("mu", np.nan)
    persist_df["sigma"] = df.get("sigma", np.nan)
    persist_df["open_line"] = df.get("open_line", np.nan)
    persist_df["delta_vs_close"] = persist_df["mu"] - persist_df["line"]
    persist_df["actual_vs_line"] = persist_df["actual"] - persist_df["line"]
    persist_df["model_abs_error"] = (persist_df["mu"] - persist_df["actual"]).abs()
    persist_df["line_abs_error"] = (persist_df["line"] - persist_df["actual"]).abs()
    persist_df["model_beats_line"] = (
        persist_df["model_abs_error"] < persist_df["line_abs_error"]
    ).astype(int)
    persist_df["is_over_hit"] = (persist_df["actual"] > persist_df["line"]).astype(int)
    persist_df["computed_at"] = datetime.now(timezone.utc).isoformat()

    persist_df = persist_df.drop_duplicates(_LINE_KEY, keep="last")

    columns = list(persist_df.columns)
    rows = persist_df.astype(object).where(persist_df.notna(), None).values.tolist()
    seasons = [(int(season),) for season in persist_df["season"].unique()]
    try:
        with get_connection() as conn:
            executemany("DELETE FROM line_accuracy_history WHERE season = ?", seasons, conn=conn)
            executemany(
                f"INSERT INTO line_accuracy_history ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                rows,
                conn=conn,
            )
            conn.commit()
        logger.info("Persisted %d records to line_accuracy_history", len(persist_df))
        return len(persist_df)
    except Exception as e:
        logger.error("Failed to persist results: %s", e)
        return 0


def save_report(report: Dict, output_dir: Path) -> Path:
    """Save JSON report to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"line_accuracy_{timestamp}.json"
    path.write_text(json.dumps(report, indent=2))
    logger.info("Report saved to %s", path)
    return path


def print_report(report: Dict) -> None:
    """Print a human-readable summary of the report."""
    print("\n" + "=" * 60)
    print("LINE ACCURACY BACKFILL REPORT")
    print("=" * 60)
    print(f"Generated: {report['generated_at']}")
    print(f"Total records analyzed: {report['total_records_analyzed']}")

    print("\n--- Hit Rate by Market ---")
    for market, stats in report.get("hit_rate_by_market", {}).items():
        print(f"  {market}: {stats['hit_rate']:.1%} ({stats['over_hits']}/{stats['total_lines']})")

    print("\n--- Average Delta vs Closing Line ---")
    for market, stats in report.get("avg_delta_vs_closing_line", {}).items():
        print(
            f"  {market}: avg={stats['avg_delta']:+.1f}  "
            f"model_higher={stats['pct_model_higher']:.1%}  "
            f"(n={stats['count']})"
        )

    print("\n--- Edge Decay (Open -> Close) ---")
    for market, stats in report.get("edge_decay_analysis", {}).items():
        print(
            f"  {market}: open_delta={stats['avg_open_delta']:+.1f}  "
            f"close_delta={stats['avg_close_delta']:+.1f}  "
            f"decay={stats['avg_decay']:+.1f}"
        )

    print("\n--- Season Type Accuracy ---")
    for label, stats in report.get("season_type_accuracy", {}).items():
        if stats["count"] == 0:
            print(f"  {label}: no data")
            continue
        model_beat = stats.get("model_beat_line_rate", 0)
        print(
            f"  {label}: n={stats['count']}  "
            f"over_hit={stats['over_hit_rate']:.1%}  "
            f"model_beats_line={model_beat:.1%}"
        )

    print("=" * 60 + "\n")


def build_season_accuracy(seasons: List[int]) -> pd.DataFrame:
    """Join each season's lines, results, and projections, one row per quote."""
    closing = load_closing_lines(seasons)
    opening = load_opening_lines(seasons)
    actuals = load_actual_stats(seasons)
    projections = load_projections(seasons)

    logger.info(
        "Loaded: %d closing lines, %d opening lines, %d actual stat rows, %d projections",
        len(closing),
        len(opening),
        len(actuals),
        len(projections),
    )

    return build_accuracy_dataset(closing, opening, actuals, projections)


def main() -> None:
    args = parse_args()
    seasons = [int(s.strip()) for s in args.seasons.split(",")]
    logger.info("Backfilling line accuracy for seasons: %s", seasons)

    dataset = build_season_accuracy(seasons)
    if dataset.empty:
        logger.warning("No matched records found. Ensure odds and stats tables are populated.")
        return

    logger.info("Matched %d records for analysis", len(dataset))

    hit_rates = compute_hit_rate_by_market(dataset)
    deltas = compute_delta_vs_closing(dataset)
    edge_decay = compute_edge_decay(dataset)
    season_type = compute_season_type_accuracy(dataset)

    report = build_report(hit_rates, deltas, edge_decay, season_type, len(dataset))
    print_report(report)

    output_dir = Path(args.output_dir) if args.output_dir else config.reports_dir
    save_report(report, output_dir)

    if args.persist:
        count = persist_results(dataset)
        logger.info("Persisted %d accuracy records", count)


if __name__ == "__main__":
    main()
