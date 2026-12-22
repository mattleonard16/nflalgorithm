"""Pregame NBA slate: who plays on a date, and who is on each roster.

The projection slate must be knowable before tipoff. It is built from
``nba_schedule`` (one row per game) joined to point-in-time rosters, never from
``nba_player_game_logs`` rows for the target date: those are box scores and do
not exist until the game is played, and whether a player appears in one is
itself the outcome (he played).

Slate resolution for a date, in order:

1. ``nba_schedule`` rows stored for the date.
2. The NBA.com scoreboard for the date (stored once fetched).
3. For a completed date only, the matchups recorded in the game logs. Only the
   game identity (game id, home, away) is read: the schedule was public before
   the game, so this leaks nothing, and it keeps offline backtests runnable.
   Which players appeared is never read for the target date.

Rosters for a date: the latest ``nba_team_rosters`` snapshot at or before the
date for each team; for a team with no snapshot, each player's most recent team
in game logs strictly before the date.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from utils.db import executemany, read_dataframe

log = logging.getLogger(__name__)

NBA_TZ = ZoneInfo("America/New_York")

# A player whose last game is older than this is not assumed to still be on
# that team. Long enough to carry rosters across an offseason.
ROSTER_LOOKBACK_DAYS = 240

SOURCE_SCOREBOARD = "nba_api_scoreboard"
SOURCE_GAME_LOG_MATCHUPS = "game_log_matchups"


def nba_today() -> str:
    """Today's date on the NBA's calendar (US Eastern)."""
    return datetime.now(NBA_TZ).date().isoformat()


def season_for_date(game_date: str) -> int:
    """NBA season year for a date: October onward is the new season."""
    dt = datetime.strptime(game_date, "%Y-%m-%d")
    return dt.year if dt.month >= 10 else dt.year - 1


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


def _games_from_scoreboard_payload(payload: dict[str, Any], game_date: str) -> list[dict]:
    """Parse the scoreboard JSON shared by the live and stats V3 endpoints."""
    games = (payload.get("scoreboard") or {}).get("games") or []
    out: list[dict] = []
    for g in games:
        home = (g.get("homeTeam") or {}).get("teamTricode")
        away = (g.get("awayTeam") or {}).get("teamTricode")
        game_id = g.get("gameId")
        if not (home and away and game_id):
            continue
        out.append(
            {
                "game_id": str(game_id),
                "game_date": str(g.get("gameEt") or game_date)[:10] or game_date,
                "home_team": str(home),
                "away_team": str(away),
                "status": g.get("gameStatusText"),
            }
        )
    return [g for g in out if g["game_date"] == game_date]


def fetch_schedule_from_api(game_date: str) -> list[dict]:
    """Fetch the slate for *game_date* from NBA.com. Returns [] on failure."""
    try:
        from nba_api.stats.endpoints import scoreboardv3

        board = scoreboardv3.ScoreboardV3(game_date=game_date, timeout=30)
        games = _games_from_scoreboard_payload(board.get_dict(), game_date)
        if games:
            return games
    except Exception as exc:
        log.warning("ScoreboardV3 fetch failed for %s: %s", game_date, exc)

    if game_date == nba_today():
        try:
            from nba_api.live.nba.endpoints import scoreboard

            return _games_from_scoreboard_payload(scoreboard.ScoreBoard().get_dict(), game_date)
        except Exception as exc:
            log.warning("Live scoreboard fetch failed for %s: %s", game_date, exc)
    return []


def save_schedule(games: list[dict], source: str = SOURCE_SCOREBOARD) -> int:
    """Upsert scheduled games into nba_schedule. Returns rows written."""
    if not games:
        return 0
    fetched_at = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            str(g["game_id"]),
            str(g["game_date"]),
            season_for_date(str(g["game_date"])),
            str(g["home_team"]),
            str(g["away_team"]),
            g.get("status"),
            source,
            fetched_at,
        )
        for g in games
    ]
    executemany(
        "INSERT OR REPLACE INTO nba_schedule "
        "(game_id, game_date, season, home_team, away_team, status, source, fetched_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    return len(rows)


def load_schedule(game_date: str) -> list[dict]:
    """Return stored games for *game_date* (empty if none or table missing)."""
    try:
        df = read_dataframe(
            "SELECT game_id, game_date, home_team, away_team, status "
            "FROM nba_schedule WHERE game_date = ? ORDER BY game_id",
            [game_date],
        )
    except Exception as exc:
        log.debug("nba_schedule unavailable: %s", exc)
        return []
    return df.to_dict("records")


def schedule_from_game_log_matchups(game_date: str) -> list[dict]:
    """Game identities for a *completed* date, from the game-log matchup strings.

    Reads only game_id, team and the home/away marker, never who played or what
    they did. Refuses dates that are not yet complete, where the logs cannot be
    a schedule (they are empty or partial before the games end).
    """
    if game_date >= nba_today():
        return []
    df = read_dataframe(
        "SELECT DISTINCT game_id, team_abbreviation, matchup "
        "FROM nba_player_game_logs WHERE game_date = ?",
        [game_date],
    )
    games: dict[str, dict] = {}
    for row in df.to_dict("records"):
        gid = str(row["game_id"])
        g = games.setdefault(
            gid,
            {"game_id": gid, "game_date": game_date, "home_team": "", "away_team": "", "status": None},
        )
        matchup = str(row.get("matchup") or "")
        if "vs." in matchup:
            g["home_team"] = str(row["team_abbreviation"])
        elif "@" in matchup:
            g["away_team"] = str(row["team_abbreviation"])
    return [g for g in games.values() if g["home_team"] and g["away_team"]]


def get_slate(game_date: str, *, fetch: bool = True) -> list[dict]:
    """Return the games scheduled on *game_date* without reading its box scores."""
    stored = load_schedule(game_date)
    if stored:
        return stored
    if fetch:
        games = fetch_schedule_from_api(game_date)
        if games:
            save_schedule(games, SOURCE_SCOREBOARD)
            return games
    games = schedule_from_game_log_matchups(game_date)
    if games:
        log.info(
            "Slate for %s taken from game-log matchups (%d games): no stored schedule",
            game_date,
            len(games),
        )
    return games


# ---------------------------------------------------------------------------
# Rosters
# ---------------------------------------------------------------------------


def fetch_team_rosters(season: int) -> list[dict]:
    """Fetch every team's current roster from NBA.com. Returns [] on failure."""
    try:
        from nba_api.stats.endpoints import commonteamroster
        from nba_api.stats.static import teams as static_teams
    except ImportError as exc:
        log.warning("nba_api unavailable for roster fetch: %s", exc)
        return []

    season_str = f"{season}-{str(season + 1)[-2:]}"
    rows: list[dict] = []
    for team in static_teams.get_teams():
        try:
            roster = commonteamroster.CommonTeamRoster(
                team_id=team["id"], season=season_str, timeout=30
            ).get_data_frames()[0]
        except Exception as exc:
            log.warning("Roster fetch failed for %s: %s", team.get("abbreviation"), exc)
            continue
        for rec in roster.to_dict("records"):
            rows.append(
                {
                    "team_abbreviation": team["abbreviation"],
                    "player_id": int(rec["PLAYER_ID"]),
                    "player_name": str(rec["PLAYER"]),
                }
            )
    return rows


def save_team_rosters(rows: list[dict], as_of_date: str) -> int:
    """Store one roster snapshot taken on *as_of_date*."""
    if not rows:
        return 0
    fetched_at = datetime.now(timezone.utc).isoformat()
    executemany(
        "INSERT OR REPLACE INTO nba_team_rosters "
        "(as_of_date, team_abbreviation, player_id, player_name, fetched_at) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (as_of_date, r["team_abbreviation"], int(r["player_id"]), r["player_name"], fetched_at)
            for r in rows
        ],
    )
    return len(rows)


def _roster_snapshots(game_date: str, teams: list[str]) -> pd.DataFrame:
    """Latest snapshot at or before *game_date*, per team."""
    if not teams:
        return pd.DataFrame(columns=["player_id", "player_name", "team_abbreviation"])
    placeholders = ",".join("?" for _ in teams)
    try:
        df = read_dataframe(
            "SELECT as_of_date, team_abbreviation, player_id, player_name "
            f"FROM nba_team_rosters WHERE as_of_date <= ? AND team_abbreviation IN ({placeholders})",
            [game_date, *teams],
        )
    except Exception as exc:
        log.debug("nba_team_rosters unavailable: %s", exc)
        return pd.DataFrame(columns=["player_id", "player_name", "team_abbreviation"])
    if df.empty:
        return df
    latest = df.groupby("team_abbreviation")["as_of_date"].transform("max")
    return df[df["as_of_date"] == latest][["player_id", "player_name", "team_abbreviation"]]


def _rosters_from_game_logs(game_date: str) -> pd.DataFrame:
    """Each player's most recent team in games strictly before *game_date*."""
    since = (date.fromisoformat(game_date) - timedelta(days=ROSTER_LOOKBACK_DAYS)).isoformat()
    df = read_dataframe(
        "SELECT player_id, player_name, team_abbreviation, game_date "
        "FROM nba_player_game_logs WHERE game_date < ? AND game_date >= ?",
        [game_date, since],
    )
    if df.empty:
        return pd.DataFrame(columns=["player_id", "player_name", "team_abbreviation"])
    df = df.sort_values(["player_id", "game_date"]).groupby("player_id").tail(1)
    return df[["player_id", "player_name", "team_abbreviation"]]


def load_slate_players(game_date: str, games: list[dict]) -> pd.DataFrame:
    """Players expected to dress for *games*, with their matchup context.

    Columns: player_id, player_name, team_abbreviation, opponent, home_game,
    game_id, matchup. Nothing is read from *game_date*'s box scores.
    """
    cols = [
        "player_id",
        "player_name",
        "team_abbreviation",
        "opponent",
        "home_game",
        "game_id",
        "matchup",
    ]
    team_ctx: dict[str, dict] = {}
    for g in games:
        home, away = str(g["home_team"]), str(g["away_team"])
        gid = str(g["game_id"])
        team_ctx[home] = {"opponent": away, "home_game": 1, "game_id": gid, "matchup": f"{home} vs. {away}"}
        team_ctx[away] = {"opponent": home, "home_game": 0, "game_id": gid, "matchup": f"{away} @ {home}"}
    if not team_ctx:
        return pd.DataFrame(columns=cols)

    teams = sorted(team_ctx)
    snap = _roster_snapshots(game_date, teams)
    from_logs = _rosters_from_game_logs(game_date)
    snap_teams = set(snap["team_abbreviation"]) if not snap.empty else set()
    snap_ids = set(snap["player_id"].astype(int)) if not snap.empty else set()
    if not from_logs.empty:
        from_logs = from_logs[
            ~from_logs["team_abbreviation"].isin(snap_teams)
            & ~from_logs["player_id"].astype(int).isin(snap_ids)
        ]
    roster = pd.concat([snap, from_logs], ignore_index=True)
    roster = roster[roster["team_abbreviation"].isin(teams)].copy()
    if roster.empty:
        return pd.DataFrame(columns=cols)

    roster["player_id"] = roster["player_id"].astype(int)
    roster = roster.drop_duplicates(subset=["player_id"], keep="first")
    for key in ("opponent", "home_game", "game_id", "matchup"):
        roster[key] = roster["team_abbreviation"].map(lambda t, k=key: team_ctx[t][k])
    return roster[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Target-date rows for feature engineering
# ---------------------------------------------------------------------------


def append_target_rows(
    history: pd.DataFrame,
    slate_players: pd.DataFrame,
    target_date: str,
) -> pd.DataFrame:
    """Append one stat-less row per slate player dated *target_date*.

    Feature engineering shifts every rolling stat by one game, so a player's
    latest historical row describes the game *before* his last one, and its
    rest/home features describe that old game. A synthetic row on the target
    date makes the same code produce the target game's features: rolling
    windows end with the most recent game, and rest, back-to-back, home and
    opponent describe the target game. Stat columns stay NaN on that row.
    """
    if slate_players.empty:
        return history.copy()
    target = slate_players[
        ["player_id", "player_name", "team_abbreviation", "game_id", "matchup"]
    ].copy()
    target["game_date"] = target_date
    target["season"] = season_for_date(target_date)
    target["_is_target"] = True
    hist = history.copy()
    hist["_is_target"] = False
    hist["game_date"] = pd.to_datetime(hist["game_date"]).dt.strftime("%Y-%m-%d")
    combined = pd.concat([hist, target], ignore_index=True, sort=False)
    combined["player_id"] = combined["player_id"].astype(int)
    return combined
