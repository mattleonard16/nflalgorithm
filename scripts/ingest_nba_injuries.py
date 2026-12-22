#!/usr/bin/env python3
"""Ingest NBA injury data into ``nba_injuries``.

Two sources, kept apart by the ``source`` column:

* **Pregame report** (``fetch_pregame_injury_report``, the default CLI mode and
  the production runner's injuries stage). Statuses published before tipoff.
  This is the only source the projection pipeline reads (see
  ``utils.nba_injury_adjustments.PREGAME_INJURY_SOURCES``). A report reflects
  status at the moment it is fetched, so it is fetched only for today's or a
  future slate; there is no way to recover a past date's pregame report.

* **Retrospective DNPs** (``detect_dnps``, ``--retrospective``). Read from the
  box score after the game: who logged 0 minutes or no line at all. That is
  the outcome, not information available pregame, so it is stored with
  ``source='game_logs'`` and never feeds a projection.

Usage:
    python scripts/ingest_nba_injuries.py --date 2026-02-17
    python scripts/ingest_nba_injuries.py --date 2026-02-17 --retrospective
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.db import execute, executemany, read_dataframe
from utils.nba_schedule import nba_today

logger = logging.getLogger(__name__)

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
SOURCE_ESPN = "espn_injury_report"
SOURCE_GAME_LOGS = "game_logs"

# Report status -> stored status. Only OUT changes projections today.
_STATUS_MAP = {
    "out": "OUT",
    "doubtful": "DOUBTFUL",
    "questionable": "QUESTIONABLE",
    "day-to-day": "QUESTIONABLE",
    "probable": "PROBABLE",
}


def _season_from_date(game_date: str) -> int:
    """NBA season starts in October: Oct 2024 -> season 2024."""
    dt = datetime.strptime(game_date, "%Y-%m-%d")
    return dt.year if dt.month >= 10 else dt.year - 1


def detect_dnps(game_date: str) -> List[Dict]:
    """Detect players who did not play on *game_date*, from its box scores.

    Retrospective only: the result is the outcome of the game and must never
    feed a projection for it. Rows carry ``source='game_logs'``.

    Algorithm:
    1. Find all teams that played on game_date from nba_player_game_logs.
    2. For each team, find the roster (all players who have appeared that season).
    3. Players on that roster who either have min=0 or are absent from the
       game_date logs are marked as DNP (status='OUT').
    """
    season = _season_from_date(game_date)

    # Teams that played on game_date
    teams_df = read_dataframe(
        "SELECT DISTINCT team_abbreviation FROM nba_player_game_logs "
        "WHERE game_date = ?",
        params=(game_date,),
    )
    if teams_df.empty:
        logger.info("No games found for %s — no DNPs to detect.", game_date)
        return []

    teams_playing = list(teams_df["team_abbreviation"])
    logger.info("Teams playing on %s: %s", game_date, teams_playing)

    # Players who actually played (min > 0)
    played_df = read_dataframe(
        "SELECT player_id, player_name, team_abbreviation, min "
        "FROM nba_player_game_logs WHERE game_date = ?",
        params=(game_date,),
    )

    played_ids = set()
    zero_min_rows: List[Dict] = []

    for row in played_df.to_dict("records"):
        minutes = row.get("min") or 0
        if float(minutes) > 0:
            played_ids.add(int(row["player_id"]))
        else:
            zero_min_rows.append(row)

    # Build per-team rosters for this season (players who appeared at least once)
    roster_df = read_dataframe(
        "SELECT DISTINCT player_id, player_name, team_abbreviation "
        "FROM nba_player_game_logs "
        "WHERE season = ? AND team_abbreviation IN ({}) ".format(
            ",".join("?" for _ in teams_playing)
        ),
        params=(season, *teams_playing),
    )

    scraped_at = datetime.now(timezone.utc).isoformat()
    injuries: List[Dict] = []

    # Players with 0 minutes logged
    for row in zero_min_rows:
        injuries.append({
            "player_id": int(row["player_id"]),
            "player_name": row["player_name"],
            "team": row.get("team_abbreviation"),
            "game_date": game_date,
            "status": "OUT",
            "reason": "DNP — 0 minutes",
            "source": SOURCE_GAME_LOGS,
            "scraped_at": scraped_at,
        })

    # Players on roster but absent from game_date entirely
    for row in roster_df.to_dict("records"):
        pid = int(row["player_id"])
        team = row["team_abbreviation"]
        if team not in teams_playing:
            continue
        if pid in played_ids:
            continue
        # Check not already captured via zero-min
        if any(i["player_id"] == pid for i in injuries):
            continue

        injuries.append({
            "player_id": pid,
            "player_name": row["player_name"],
            "team": team,
            "game_date": game_date,
            "status": "OUT",
            "reason": "DNP — absent from game log",
            "source": SOURCE_GAME_LOGS,
            "scraped_at": scraped_at,
        })

    logger.info("Detected %d DNPs for %s", len(injuries), game_date)
    return injuries


def _normalize_name(name: str) -> str:
    import re
    import unicodedata

    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    text = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", text)
    return " ".join(text.split())


def _team_name_to_abbreviation() -> Dict[str, str]:
    try:
        from nba_api.stats.static import teams as static_teams
    except ImportError:
        return {}
    return {t["full_name"].lower(): t["abbreviation"] for t in static_teams.get_teams()}


def _fetch_espn_payload() -> dict:
    import requests

    resp = requests.get(ESPN_INJURIES_URL, timeout=20)
    resp.raise_for_status()
    return resp.json()


def parse_espn_injuries(
    payload: dict,
    game_date: str,
    scraped_at: str,
    player_lookup: Dict[tuple, int],
    team_lookup: Dict[str, str],
) -> List[Dict]:
    """Turn ESPN's league injury payload into nba_injuries rows.

    *player_lookup* maps (team_abbreviation, normalized name) to player_id.
    Entries whose team or player cannot be resolved are skipped.
    """
    rows: List[Dict] = []
    for team_block in payload.get("injuries") or []:
        team = team_lookup.get(str(team_block.get("displayName", "")).lower())
        if not team:
            continue
        for item in team_block.get("injuries") or []:
            athlete = item.get("athlete") or {}
            name = athlete.get("displayName")
            status = _STATUS_MAP.get(str(item.get("status", "")).strip().lower())
            if not name or not status:
                continue
            pid = player_lookup.get((team, _normalize_name(name)))
            if pid is None:
                continue
            rows.append(
                {
                    "player_id": int(pid),
                    "player_name": str(name),
                    "team": team,
                    "game_date": game_date,
                    "status": status,
                    "reason": item.get("shortComment") or (item.get("details") or {}).get("type"),
                    "source": SOURCE_ESPN,
                    "scraped_at": scraped_at,
                }
            )
    return rows


def _player_lookup(before_date: str) -> Dict[tuple, int]:
    """(team, normalized name) -> player_id from games before *before_date*."""
    df = read_dataframe(
        "SELECT player_id, player_name, team_abbreviation, game_date "
        "FROM nba_player_game_logs WHERE game_date < ?",
        params=(before_date,),
    )
    if df.empty:
        return {}
    df = df.sort_values("game_date").groupby("player_id").tail(1)
    return {
        (str(r["team_abbreviation"]), _normalize_name(r["player_name"])): int(r["player_id"])
        for r in df.to_dict("records")
    }


def fetch_pregame_injury_report(game_date: str, payload: dict | None = None) -> List[Dict]:
    """Fetch the current injury report as pregame statuses for *game_date*.

    Refuses past dates: the report describes status now, and stamping it on a
    completed date would hand a backtest information it did not have.
    """
    if game_date < nba_today():
        logger.warning(
            "No pregame injury report for past date %s: reports cannot be recovered after "
            "the fact. Projections for it run without injury adjustments.",
            game_date,
        )
        return []
    if payload is None:
        try:
            payload = _fetch_espn_payload()
        except Exception as exc:
            logger.warning("Injury report fetch failed: %s", exc)
            return []
    scraped_at = datetime.now(timezone.utc).isoformat()
    rows = parse_espn_injuries(
        payload,
        game_date,
        scraped_at,
        _player_lookup(game_date),
        _team_name_to_abbreviation(),
    )
    logger.info("Pregame injury report for %s: %d players listed", game_date, len(rows))
    return rows


def save_pregame_report(injuries: List[Dict], game_date: str) -> int:
    """Replace *game_date*'s pregame rows with this report.

    The latest report wins: a player upgraded since the last fetch drops out.
    Retrospective game-log rows are left alone.
    """
    execute(
        "DELETE FROM nba_injuries WHERE game_date = ? AND source = ?",
        (game_date, SOURCE_ESPN),
    )
    if not injuries:
        return 0
    sql = """
        INSERT OR REPLACE INTO nba_injuries
            (player_id, player_name, team, game_date, status, reason, source, scraped_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    executemany(
        sql,
        [
            (
                r["player_id"],
                r["player_name"],
                r.get("team"),
                r["game_date"],
                r["status"],
                r.get("reason"),
                r["source"],
                r["scraped_at"],
            )
            for r in injuries
        ],
    )
    logger.info("Saved %d pregame injury rows for %s.", len(injuries), game_date)
    return len(injuries)


def save_injuries(injuries: List[Dict]) -> int:
    """Persist injury rows to nba_injuries. Returns count written."""
    if not injuries:
        return 0

    sql = """
        INSERT OR IGNORE INTO nba_injuries
            (player_id, player_name, team, game_date, status, reason, source, scraped_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = [
        (
            r["player_id"],
            r["player_name"],
            r.get("team"),
            r["game_date"],
            r["status"],
            r.get("reason"),
            r.get("source"),
            r["scraped_at"],
        )
        for r in injuries
    ]

    executemany(sql, params)
    logger.info("Saved %d injury rows to nba_injuries.", len(params))
    return len(params)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest NBA injury / DNP data.")
    parser.add_argument(
        "--date",
        type=str,
        required=True,
        metavar="YYYY-MM-DD",
        help="Game date to process",
    )
    parser.add_argument(
        "--retrospective",
        action="store_true",
        help="Record post-game DNPs from box scores (never used by projections)",
    )
    args = parser.parse_args()

    try:
        datetime.strptime(args.date, "%Y-%m-%d")
    except ValueError:
        logger.error("Invalid date format: %s. Use YYYY-MM-DD.", args.date)
        sys.exit(1)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.retrospective:
        count = save_injuries(detect_dnps(args.date))
        logger.info("Done. %d retrospective DNP rows written for %s.", count, args.date)
        return
    count = save_pregame_report(fetch_pregame_injury_report(args.date), args.date)
    logger.info("Done. %d pregame injury rows written for %s.", count, args.date)


if __name__ == "__main__":
    main()
