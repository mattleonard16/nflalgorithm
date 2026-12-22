#!/usr/bin/env python3
"""
Ingest Real NFL Data with nflreadpy
===================================

Fetches actual NFL weekly stats and populates the database for accurate predictions.
This replaces synthetic data with real player performance data.

Usage:
    python scripts/ingest_real_nfl_data.py --season 2024 --through-week 12
"""

import argparse
import logging

# Add project root to path
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import nflreadpy as nfl
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from utils.db import (
    execute,
    executemany,
    fetchone,
    get_connection,
    is_sqlite_connection,
    read_dataframe,
)
from utils.game_context import CONTEXT_COLUMNS, extract_game_context, home_favored_by
from utils.player_id_utils import canonicalize_team, make_player_id, normalize_name

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

GAME_COLUMNS = (
    "game_id",
    "season",
    "week",
    "home_team",
    "away_team",
    "kickoff_utc",
    "game_date",
    "venue",
    # Pregame context the schedule feed already carries. See
    # utils.game_context for the conventions these follow.
    "spread_line",
    "total_line",
    "temp",
    "wind",
    "roof",
    "surface",
    "div_game",
)

# A season feed must represent essentially the whole league before it can
# authoritatively remove players that disappeared from the source snapshot.
NFL_TEAM_COUNT = 32
MIN_PLAYERS_PER_TEAM_FOR_AUTHORITATIVE_ROSTER = 40
MIN_EXISTING_ROSTER_RETENTION = 0.90

ROLE_PRIORS: dict[str, dict[str, float]] = {
    "QB": {
        "snap_percentage": 75.0,
        "rushing_attempts": 3.0,
        "targets": 0.0,
        "passing_attempts": 28.0,
        "target_share": 0.0,
        "air_yards": 0.0,
        "yac_yards": 0.0,
        "red_zone_touches": 0.5,
    },
    "RB": {
        "snap_percentage": 38.0,
        "rushing_attempts": 8.0,
        "targets": 2.5,
        "passing_attempts": 0.0,
        "target_share": 0.08,
        "air_yards": 5.0,
        "yac_yards": 18.0,
        "red_zone_touches": 1.5,
    },
    "WR": {
        "snap_percentage": 55.0,
        "rushing_attempts": 0.3,
        "targets": 4.5,
        "passing_attempts": 0.0,
        "target_share": 0.14,
        "air_yards": 52.0,
        "yac_yards": 18.0,
        "red_zone_touches": 0.8,
    },
    "TE": {
        "snap_percentage": 52.0,
        "rushing_attempts": 0.0,
        "targets": 3.5,
        "passing_attempts": 0.0,
        "target_share": 0.11,
        "air_yards": 30.0,
        "yac_yards": 14.0,
        "red_zone_touches": 0.8,
    },
    "FB": {
        "snap_percentage": 22.0,
        "rushing_attempts": 1.0,
        "targets": 0.8,
        "passing_attempts": 0.0,
        "target_share": 0.03,
        "air_yards": 3.0,
        "yac_yards": 5.0,
        "red_zone_touches": 0.4,
    },
}


def default_history_seasons(target_season: int) -> list[int]:
    """Return the configured number of immediately preceding NFL seasons."""
    history_depth = max(1, len(config.pipeline.default_seasons))
    return list(range(target_season - history_depth, target_season))


def _load_nflverse_by_season(
    loader: Callable[[List[int]], Any],
    seasons: Sequence[int],
    dataset_name: str,
    *,
    optional_missing_seasons: Sequence[int] = (),
    suppress_errors: bool = False,
) -> pd.DataFrame:
    """Load each season independently so an unpublished feed does not hide history."""
    frames: list[pd.DataFrame] = []
    optional_missing = set(optional_missing_seasons)
    for season in dict.fromkeys(seasons):
        try:
            frame = _load_season_with_retry(loader, season, dataset_name)
        except Exception as exc:
            missing_optional_feed = season in optional_missing and _is_missing_feed_error(exc)
            if suppress_errors or missing_optional_feed:
                logger.warning("Could not fetch %s for %s: %s", dataset_name, season, exc)
                continue
            raise
        if not frame.empty:
            if "season" not in frame.columns:
                frame = frame.copy()
                frame["season"] = season
            frames.append(frame)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_RETRY_BASE_SECONDS = 2.0
_TRANSIENT_REQUEST_ERRORS = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def _load_season_with_retry(
    loader: Callable[[List[int]], Any], season: int, dataset_name: str
) -> pd.DataFrame:
    """Load one season, retrying a dropped connection, timeout, or server error.

    nflreadpy makes a single request with no retry, and one connection reset on a
    history file killed the 2026-09-30 Wednesday run. After the last attempt the
    original error is raised, so history still fails loud.
    """
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            return loader([season]).to_pandas()
        except Exception as exc:
            if attempt == DOWNLOAD_ATTEMPTS or not _is_transient_download_error(exc):
                raise
            delay = DOWNLOAD_RETRY_BASE_SECONDS * 2 ** (attempt - 1)
            logger.warning(
                "Download of %s for %s failed (%s); retrying in %.0fs (attempt %d of %d)",
                dataset_name,
                season,
                type(exc).__name__,
                delay,
                attempt + 1,
                DOWNLOAD_ATTEMPTS,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def _is_transient_download_error(exc: Exception) -> bool:
    """Return whether a download failed in a way that a retry can fix.

    nflreadpy wraps every requests failure in the builtin ConnectionError, a 404
    included, so the cause decides. A missing feed is never transient.
    """
    if _is_missing_feed_error(exc):
        return False
    saw_request_error = False
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, _TRANSIENT_REQUEST_ERRORS):
            return True
        if isinstance(current, requests.exceptions.RequestException):
            saw_request_error = True
            status = getattr(getattr(current, "response", None), "status_code", None)
            if status is not None and (status == 429 or status >= 500):
                return True
        current = current.__cause__
    # A bare reset or refused connection that never went through requests.
    return not saw_request_error and isinstance(exc, ConnectionError)


def _is_missing_feed_error(exc: Exception) -> bool:
    """Return whether nflreadpy failed because a season artifact is not published yet."""
    if isinstance(exc, FileNotFoundError):
        return True

    # During the offseason, roster-year loaders accept the upcoming season but
    # stats-year loaders (load_rosters_weekly, load_injuries, load_player_stats)
    # reject it with a range ValueError before any fetch. For a season already
    # declared optional-missing, that rejection means "not published yet", not a
    # caller bug — history seasons are never optional, so they still fail loud.
    if isinstance(exc, ValueError) and "Season must be between" in str(exc):
        return True

    current: BaseException | None = exc
    while current is not None:
        response = getattr(current, "response", None)
        if getattr(response, "status_code", None) == 404:
            return True
        current = current.__cause__
    return False


def fetch_weekly_stats(seasons: List[int]) -> pd.DataFrame:
    """Fetch weekly player stats from nflreadpy (nflverse)."""
    logger.info(f"Fetching weekly data for seasons: {seasons}")
    current_season = nfl.get_current_season(roster=True)
    weekly = _load_nflverse_by_season(
        nfl.load_player_stats,
        seasons,
        "weekly player stats",
        optional_missing_seasons=[current_season],
    )
    logger.info(f"Fetched {len(weekly)} total player-week rows")
    return weekly


def fetch_snap_counts(seasons: List[int]) -> pd.DataFrame:
    """Fetch snap count data for usage metrics."""
    logger.info(f"Fetching snap counts for seasons: {seasons}")
    snaps = _load_nflverse_by_season(
        nfl.load_snap_counts, seasons, "snap counts", suppress_errors=True
    )
    logger.info(f"Fetched {len(snaps)} snap count rows")
    return snaps


def fetch_rosters(seasons: List[int]) -> pd.DataFrame:
    """Fetch rosters from nflreadpy.

    Returns DataFrame with (at least) gsis_id, full_name/player_name, team,
    season, birth_date. An unpublished current-season feed is treated as empty;
    other failures propagate so production does not silently lose roster context.
    """
    logger.info(f"Fetching rosters for seasons: {seasons}")
    current_season = nfl.get_current_season(roster=True)
    rosters = _load_nflverse_by_season(
        nfl.load_rosters,
        seasons,
        "rosters",
        optional_missing_seasons=[current_season],
    )
    logger.info(f"Fetched {len(rosters)} roster rows")
    return rosters


def fetch_weekly_rosters(seasons: List[int]) -> pd.DataFrame:
    """Fetch week-versioned roster status and experience fields."""
    current_season = nfl.get_current_season(roster=True)
    return _load_nflverse_by_season(
        nfl.load_rosters_weekly,
        seasons,
        "weekly rosters",
        optional_missing_seasons=[current_season],
    )


def fetch_depth_charts(seasons: List[int]) -> pd.DataFrame:
    """Fetch depth position/rank context and retain the requested season."""
    current_season = nfl.get_current_season(roster=True)
    return _load_nflverse_by_season(
        nfl.load_depth_charts,
        seasons,
        "depth charts",
        optional_missing_seasons=[current_season],
    )


def fetch_injuries(seasons: List[int]) -> pd.DataFrame:
    """Fetch report and practice availability context."""
    current_season = nfl.get_current_season(roster=True)
    return _load_nflverse_by_season(
        nfl.load_injuries,
        seasons,
        "injuries",
        optional_missing_seasons=[current_season],
    )


def fetch_schedules(seasons: List[int]) -> pd.DataFrame:
    """Fetch game schedules from nflreadpy.

    Returns DataFrame with season, week, home_team, away_team, gameday.
    An unpublished current-season feed is treated as empty; other failures
    propagate so production does not silently lose schedule context.
    """
    logger.info(f"Fetching schedules for seasons: {seasons}")
    current_season = nfl.get_current_season(roster=True)
    schedule = _load_nflverse_by_season(
        nfl.load_schedules,
        seasons,
        "schedules",
        optional_missing_seasons=[current_season],
    )
    logger.info(f"Fetched {len(schedule)} schedule rows")
    return schedule


def fetch_pbp_red_zone(seasons: List[int]) -> pd.DataFrame:
    """Aggregate per-player red-zone touches from play-by-play.

    Counts plays inside the 20-yard line (yardline_100 <= 20) where the player
    was either the rusher (rush_attempt == 1) or a pass target
    (pass_attempt == 1 and receiver_player_id == player). Returns a
    DataFrame with columns (player_id, season, week, red_zone_touches).
    Empty DataFrame on failure.
    """
    logger.info(f"Fetching pbp for seasons: {seasons} (red-zone touches)")
    needed = ["season", "week", "yardline_100", "rusher_player_id", "receiver_player_id"]
    aggregates: list[pd.DataFrame] = []

    for season in dict.fromkeys(seasons):
        try:
            pbp = nfl.load_pbp([season])
        except Exception as exc:
            logger.warning("Could not fetch play-by-play for %s: %s", season, exc)
            continue

        missing = set(needed) - set(pbp.columns)
        if missing:
            logger.warning(
                "pbp for %s missing columns %s — red_zone_touches falls back to derived formula.",
                season,
                sorted(missing),
            )
            continue

        # PBP is the largest nflverse feed. Trim it in Polars before converting
        # the small red-zone slice to pandas.
        red_zone = pbp.filter(pbp["yardline_100"] <= 20).select(needed).to_pandas()
        rushers = red_zone.dropna(subset=["rusher_player_id"])[
            ["season", "week", "rusher_player_id"]
        ].rename(columns={"rusher_player_id": "player_gsis_id"})
        receivers = red_zone.dropna(subset=["receiver_player_id"])[
            ["season", "week", "receiver_player_id"]
        ].rename(columns={"receiver_player_id": "player_gsis_id"})
        touches = pd.concat([rushers, receivers], ignore_index=True)
        if touches.empty:
            continue
        aggregates.append(
            touches.groupby(["player_gsis_id", "season", "week"], as_index=False)
            .size()
            .rename(columns={"size": "red_zone_touches"})
        )

    if not aggregates:
        return pd.DataFrame()
    result = pd.concat(aggregates, ignore_index=True)
    logger.info("Aggregated %d player-week red-zone touch rows.", len(result))
    return result


def _normalize_name_for_merge(name: str) -> str:
    """Strip accents and punctuation, drop suffix tokens, lowercase, squash.

    nflreadpy weekly stats expose `player_name` as "A.Rodgers" and
    `player_display_name` as "Aaron Rodgers". snap_counts exposes
    `player` as "Aaron Rodgers". Normalizing both sides to lowercased
    alphanumerics lets the join survive punctuation/suffix drift
    (Jr/Sr/III, hyphenation, apostrophes).

    Punctuation must go before suffixes are dropped: the old order only
    stripped a trailing " jr", so "Michael Pittman Jr." keyed as
    "michaelpittmanjr" against snap counts' "michaelpittman" and every such
    player got snap_percentage 0. ``normalize_name`` is the same rule the
    player ids use (suffix tokens jr/sr/ii/iii/iv/v anywhere in the name).
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    return normalize_name(str(name)).replace(" ", "")


def _snap_counts_by_gsis(
    snaps_norm: pd.DataFrame, snaps: pd.DataFrame, rosters: Optional[pd.DataFrame]
) -> pd.DataFrame:
    """Aggregate snap counts per (gsis_id, season, week) through PFR ids.

    Returns columns gsis_id, season, week, _id_snaps, _id_pct, or an empty
    frame when either feed lacks the PFR id.
    """
    if (
        rosters is None
        or rosters.empty
        or "pfr_player_id" not in snaps.columns
        or not {"pfr_id", "gsis_id"}.issubset(rosters.columns)
    ):
        return pd.DataFrame()
    bridge = rosters[["pfr_id", "gsis_id"]].dropna()
    bridge = bridge.assign(
        pfr_id=bridge["pfr_id"].astype(str).str.strip(),
        gsis_id=bridge["gsis_id"].astype(str).str.strip(),
    )
    bridge = bridge[(bridge["pfr_id"] != "") & (bridge["gsis_id"] != "")].drop_duplicates()
    # A PFR id that maps to two gsis ids is ambiguous; leave it to the name merge.
    bridge = bridge[~bridge["pfr_id"].duplicated(keep=False)]
    if bridge.empty:
        return pd.DataFrame()
    gsis_by_pfr = dict(zip(bridge["pfr_id"], bridge["gsis_id"]))
    keyed = snaps_norm.assign(
        gsis_id=snaps.loc[snaps_norm.index, "pfr_player_id"]
        .astype("string")
        .str.strip()
        .map(gsis_by_pfr)
    ).dropna(subset=["gsis_id"])
    if keyed.empty:
        return pd.DataFrame()
    return keyed.groupby(["gsis_id", "season", "week"], as_index=False).agg(
        _id_snaps=("offense_snaps", "sum"), _id_pct=("offense_pct", "max")
    )


def _merge_snap_counts(
    df: pd.DataFrame, snaps: pd.DataFrame, rosters: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Left-join snap counts into stats df.

    Keys on (normalized full name, season, week, team) using
    canonicalized team and a punctuation-stripped lowercased name.
    Stats `player_display_name` (preferred) or `player_name` is matched
    against snap_counts `player`. Aggregates per key with
    sum(offense_snaps) and max(offense_pct) to absorb duplicate rows.
    When ``rosters`` is given and both feeds carry PFR ids, a match through
    ``pfr_player_id`` -> roster ``pfr_id`` -> ``gsis_id`` overrides the name
    match; the name merge remains the fallback.

    Returns df with ``snap_count`` and ``snap_percentage`` (0–100).
    Unmatched rows fall back to 0 — the schema declares both NOT NULL
    DEFAULT 0, and NULL binds would otherwise fail insert.
    """
    df = df.copy()
    df["snap_count"] = 0.0
    df["snap_percentage"] = 0.0

    if snaps is None or snaps.empty:
        logger.info("No snap_counts data — snap fields default to 0.")
        return df

    needed = {"player", "season", "week", "team", "offense_snaps", "offense_pct"}
    missing = needed - set(snaps.columns)
    if missing:
        logger.warning(
            "load_snap_counts missing columns %s — snap fields default to 0.", sorted(missing)
        )
        return df

    snaps_norm = snaps[["player", "season", "week", "team", "offense_snaps", "offense_pct"]].copy()
    snaps_norm["team"] = snaps_norm["team"].apply(canonicalize_team)
    snaps_norm["_name_key"] = snaps_norm["player"].apply(_normalize_name_for_merge)
    # offense_pct from nflreadpy is a 0–1 fraction; rescale to 0–100 if so.
    pct_max = snaps_norm["offense_pct"].dropna().max()
    if pd.notna(pct_max) and pct_max <= 1.5:
        snaps_norm["offense_pct"] = snaps_norm["offense_pct"] * 100.0

    agg = snaps_norm.groupby(["_name_key", "season", "week", "team"], as_index=False).agg(
        offense_snaps=("offense_snaps", "sum"), offense_pct=("offense_pct", "max")
    )

    # Prefer player_display_name ("Aaron Rodgers") over player_name ("A.Rodgers")
    df_name_source = df.get("player_display_name")
    if df_name_source is None or df_name_source.isna().all():
        df_name_source = df["player_name"]
    df["_name_key"] = df_name_source.fillna(df["player_name"]).apply(_normalize_name_for_merge)

    merged = df.merge(
        agg,
        how="left",
        on=["_name_key", "season", "week", "team"],
    )
    merged["snap_count"] = merged["offense_snaps"].fillna(0.0)
    merged["snap_percentage"] = merged["offense_pct"].fillna(0.0)
    merged = merged.drop(columns=["offense_snaps", "offense_pct", "_name_key"])

    # Names miss nickname vs legal name ("Chig" vs "Chigoziem" Okonkwo, "Bam"
    # vs "Zonovan" Knight). When both feeds carry PFR ids, key snaps on
    # pfr_player_id -> roster pfr_id -> gsis_id and let that win.
    by_id = _snap_counts_by_gsis(snaps_norm, snaps, rosters)
    if not by_id.empty and "gsis_id" in merged.columns:
        merged = merged.merge(by_id, how="left", on=["gsis_id", "season", "week"])
        id_matched = merged["_id_snaps"].notna()
        merged.loc[id_matched, "snap_count"] = merged.loc[id_matched, "_id_snaps"]
        merged.loc[id_matched, "snap_percentage"] = merged.loc[id_matched, "_id_pct"]
        merged = merged.drop(columns=["_id_snaps", "_id_pct"])

    matched = (merged["snap_percentage"] > 0).sum()
    logger.info(
        "Snap merge: matched %d / %d player-weeks (%.1f%%).",
        int(matched),
        len(merged),
        100.0 * matched / max(1, len(merged)),
    )
    return merged


def _merge_age_from_rosters(
    df: pd.DataFrame, rosters: pd.DataFrame, game_date_col: str = "game_date"
) -> pd.DataFrame:
    """Compute player age at game_date by joining rosters on gsis_id+season.

    df must already have `gsis_id` (the nflverse player_id) and `game_date`.
    Falls back to 26 only when birth_date is unknown (existing schema requires
    NOT NULL). Logs the fallback rate so it can be monitored against the ≤2%
    acceptance criterion in FR-T0-6.
    """
    df = df.copy()
    if rosters is None or rosters.empty or "gsis_id" not in rosters.columns:
        logger.warning("No rosters or rosters missing gsis_id — age falls back to 26 for all rows.")
        df["age"] = 26
        return df
    needed = {"gsis_id", "season", "birth_date"}
    missing = needed - set(rosters.columns)
    if missing:
        logger.warning("Rosters missing columns %s — age falls back to 26.", sorted(missing))
        df["age"] = 26
        return df
    # One birth_date per gsis_id (per-season rows can repeat the same DoB).
    bd = rosters.dropna(subset=["gsis_id", "birth_date"]).drop_duplicates(
        subset=["gsis_id"], keep="last"
    )[["gsis_id", "birth_date"]]
    merged = df.merge(bd, how="left", on="gsis_id")
    game_date = pd.to_datetime(merged[game_date_col], errors="coerce")
    birth = pd.to_datetime(merged["birth_date"], errors="coerce")
    # Calendar-age at game_date (no leap-day adjustment — close enough).
    delta_days = (game_date - birth).dt.days
    age = (delta_days / 365.25).round().astype("Int64")
    # Fallback for unknown birth_date OR game_date.
    fallback_mask = age.isna()
    fallback_rate = float(fallback_mask.mean()) if len(merged) else 0.0
    logger.info(
        "Age fallback rate (real → 26): %.2f%% (%d / %d rows).",
        100.0 * fallback_rate,
        int(fallback_mask.sum()),
        len(merged),
    )
    age = age.fillna(26).astype(int)
    merged["age"] = age
    return merged.drop(columns=["birth_date"], errors="ignore")


def _merge_game_date_from_schedule(df: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Attach real `game_date` to player-week rows from schedules.

    df keys: season, week, team. Schedules: season, week, home_team, away_team,
    gameday. Player team matches either home or away. Falls back to
    f"{season}-09-01" (regular-season start) if no schedule match — same
    NOT NULL constraint applies.
    """
    df = df.copy()
    if schedule is None or schedule.empty:
        logger.warning("No schedules — game_date falls back to {season}-09-01.")
        df["game_date"] = df["season"].astype(str) + "-09-01"
        return df
    needed = {"season", "week", "home_team", "away_team", "gameday"}
    missing = needed - set(schedule.columns)
    if missing:
        logger.warning(
            "Schedule missing columns %s — game_date falls back to {season}-09-01.", sorted(missing)
        )
        df["game_date"] = df["season"].astype(str) + "-09-01"
        return df
    sched = schedule[["season", "week", "home_team", "away_team", "gameday"]].copy()
    sched["home_team"] = sched["home_team"].apply(canonicalize_team)
    sched["away_team"] = sched["away_team"].apply(canonicalize_team)
    home = sched[["season", "week", "home_team", "gameday"]].rename(columns={"home_team": "team"})
    away = sched[["season", "week", "away_team", "gameday"]].rename(columns={"away_team": "team"})
    all_teams = pd.concat([home, away], ignore_index=True).drop_duplicates(
        subset=["season", "week", "team"]
    )
    merged = df.merge(all_teams, how="left", on=["season", "week", "team"])
    fallback_mask = merged["gameday"].isna()
    if fallback_mask.any():
        logger.info(
            "game_date fallback rate: %.2f%% (%d / %d rows).",
            100.0 * float(fallback_mask.mean()),
            int(fallback_mask.sum()),
            len(merged),
        )
    merged["game_date"] = merged["gameday"].fillna(merged["season"].astype(str) + "-09-01")
    return merged.drop(columns=["gameday"])


def _merge_red_zone_from_pbp(df: pd.DataFrame, pbp_rz: pd.DataFrame) -> pd.DataFrame:
    """Replace synthetic red_zone_touches with pbp-derived counts when available.

    df must have gsis_id, season, week. Falls back to the existing derived
    formula (rushing_attempts * 0.15 + receptions * 0.1) when pbp empty.
    """
    df = df.copy()
    if pbp_rz is None or pbp_rz.empty:
        return df  # caller already populated synthetic value
    merged = df.merge(
        pbp_rz,
        how="left",
        left_on=["gsis_id", "season", "week"],
        right_on=["player_gsis_id", "season", "week"],
    )
    real_rz = (
        merged["red_zone_touches_y"]
        if "red_zone_touches_y" in merged.columns
        else merged.get("red_zone_touches")
    )
    if real_rz is None:
        return df
    # Prefer real value; fall back to synthetic where no pbp row.
    synthetic = merged.get("red_zone_touches_x", merged.get("red_zone_touches"))
    merged["red_zone_touches"] = real_rz.fillna(synthetic).astype(float)
    drop_cols = [
        c
        for c in ("red_zone_touches_x", "red_zone_touches_y", "player_gsis_id")
        if c in merged.columns
    ]
    return merged.drop(columns=drop_cols)


def _compute_actual_game_script(
    df: pd.DataFrame,
    schedule: Optional[pd.DataFrame] = None,
    pbp: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute and assign empirical game_script to player stats.

    Follows the canonical NFL analytics convention:
    game_script = average score differential across the contest
    (positive = leading, negative = trailing).
    """
    df = df.copy()
    if df.empty:
        df["game_script"] = 0.0
        return df

    script_map: dict[tuple[int, int, str], float] = {}

    # 1. Try play-by-play average score differential if provided
    if pbp is not None and not pbp.empty and {"season", "week", "posteam", "score_differential"}.issubset(pbp.columns):
        clean_pbp = pbp.dropna(subset=["season", "week", "posteam", "score_differential"]).copy()
        clean_pbp["_team"] = clean_pbp["posteam"].apply(canonicalize_team)
        clean_pbp["_season"] = pd.to_numeric(clean_pbp["season"], errors="coerce").fillna(0).astype(int)
        clean_pbp["_week"] = pd.to_numeric(clean_pbp["week"], errors="coerce").fillna(0).astype(int)
        clean_pbp["_diff"] = pd.to_numeric(clean_pbp["score_differential"], errors="coerce")
        means = clean_pbp.groupby(["_season", "_week", "_team"])["_diff"].mean()
        for (s, w, t), val in means.items():
            if pd.notna(val):
                script_map[(s, w, t)] = float(val)

    # 2. Fall back to schedule final scores: (home_score - away_score) / 2.0
    if schedule is not None and not schedule.empty:
        required_cols = {"season", "week", "home_team", "away_team", "home_score", "away_score"}
        if required_cols.issubset(schedule.columns):
            for row in schedule.itertuples(index=False):
                row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(schedule.columns, row))
                s = row_dict.get("season")
                w = row_dict.get("week")
                home = row_dict.get("home_team")
                away = row_dict.get("away_team")
                h_score = row_dict.get("home_score")
                a_score = row_dict.get("away_score")

                if s is None or w is None or not home or not away:
                    continue
                if pd.isna(h_score) or pd.isna(a_score):
                    continue

                try:
                    s_int = int(s)
                    w_int = int(w)
                    h_val = float(h_score)
                    a_val = float(a_score)
                except (TypeError, ValueError):
                    continue

                h_team = canonicalize_team(str(home))
                a_team = canonicalize_team(str(away))

                home_key = (s_int, w_int, h_team)
                if home_key not in script_map:
                    script_map[home_key] = float((h_val - a_val) / 2.0)

                away_key = (s_int, w_int, a_team)
                if away_key not in script_map:
                    script_map[away_key] = float((a_val - h_val) / 2.0)

    if "team" in df.columns and "season" in df.columns and "week" in df.columns:
        s_series = pd.to_numeric(df["season"], errors="coerce").fillna(0).astype(int)
        w_series = pd.to_numeric(df["week"], errors="coerce").fillna(0).astype(int)
        t_series = df["team"].apply(canonicalize_team)
        keys = list(zip(s_series, w_series, t_series))
        df["game_script"] = [script_map.get(k, 0.0) for k in keys]
    else:
        df["game_script"] = 0.0

    return df


def transform_to_enhanced_stats(
    weekly: pd.DataFrame,
    snaps: pd.DataFrame,
    rosters: Optional[pd.DataFrame] = None,
    schedule: Optional[pd.DataFrame] = None,
    pbp_rz: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Transform nflreadpy format to player_stats_enhanced format."""
    logger.info("Transforming data to player_stats_enhanced format...")

    # Filter to skill positions
    positions = ["QB", "RB", "WR", "TE", "FB"]
    df = weekly[weekly["position"].isin(positions)].copy()

    # nflreadpy uses 'team' instead of 'recent_team'
    team_col = "team" if "team" in df.columns else "recent_team"

    # Preserve nflverse gsis_id BEFORE we overwrite player_id with our local
    # canonical ID (needed for roster/pbp joins).
    df["gsis_id"] = df["player_id"]

    # Create player_id using our convention
    df["player_id"] = df.apply(lambda r: make_player_id(r["player_name"], r[team_col]), axis=1)

    # Map columns to our schema
    df["name"] = df["player_display_name"].fillna(df["player_name"])
    df["team"] = df[team_col].apply(canonicalize_team)
    df["opponent"] = df["opponent_team"].apply(canonicalize_team)
    unscoped = df["team"].fillna("").astype(str).str.strip() == ""
    if unscoped.any():
        logger.warning(
            "Dropping %s player-week rows whose team did not canonicalize",
            int(unscoped.sum()),
        )
        df = df.loc[~unscoped].copy()

    # Stats mapping - handle both nflreadpy and nfl_data_py column names
    df["rushing_yards"] = df["rushing_yards"].fillna(0).astype(float)
    carries_col = "carries" if "carries" in df.columns else "rushing_attempts"
    df["rushing_attempts"] = (
        df[carries_col].fillna(0).astype(float) if carries_col in df.columns else 0.0
    )
    df["receiving_yards"] = df["receiving_yards"].fillna(0).astype(float)
    df["receptions"] = df["receptions"].fillna(0).astype(float)
    df["targets"] = df["targets"].fillna(0).astype(float)
    df["passing_yards"] = df["passing_yards"].fillna(0).astype(float)
    att_col = "attempts" if "attempts" in df.columns else "passing_attempts"
    df["passing_attempts"] = df[att_col].fillna(0).astype(float) if att_col in df.columns else 0.0

    # Touchdowns (T1 #12) — persisted so TD props can be priced; older fixtures
    # and pre-TD sources default to 0 like passing_attempts above.
    for td_col in ("passing_tds", "rushing_tds", "receiving_tds"):
        df[td_col] = df[td_col].fillna(0).astype(float) if td_col in df.columns else 0.0

    # Derived metrics
    df["target_share"] = (
        df["target_share"].fillna(0).astype(float) if "target_share" in df.columns else 0.0
    )
    air_yards_col = "receiving_air_yards" if "receiving_air_yards" in df.columns else "air_yards"
    df["air_yards"] = (
        df[air_yards_col].fillna(0).astype(float) if air_yards_col in df.columns else 0.0
    )
    yac_col = (
        "receiving_yards_after_catch"
        if "receiving_yards_after_catch" in df.columns
        else "yac_yards"
    )
    df["yac_yards"] = df[yac_col].fillna(0).astype(float) if yac_col in df.columns else 0.0

    df = _merge_snap_counts(df, snaps, rosters)

    # Real game_date from schedules (T0 #6) — must precede age so the age
    # calculation uses the actual kickoff day.
    df = _merge_game_date_from_schedule(df, schedule if schedule is not None else pd.DataFrame())

    # Real age from rosters (T0 #6) — falls back to 26 only when birth_date
    # missing (schema is NOT NULL).
    df = _merge_age_from_rosters(df, rosters if rosters is not None else pd.DataFrame())

    # Regular-season games played per player up to each week. Keyed on gsis_id
    # because player_id embeds the team and restarts the count after a trade
    # (Davante Adams, NYJ 2024 W7: 1). Postseason rows carry the season total.
    gsis_key = df["gsis_id"].astype("string").str.strip()
    df["_games_key"] = gsis_key.where(gsis_key.notna() & (gsis_key != ""), df["player_id"])
    if "season_type" in df.columns:
        is_regular = df["season_type"].astype("string").str.upper().eq("REG").fillna(False)
    else:
        is_regular = _is_regular_season_week(df["season"], df["week"])
    df = df.sort_values(["_games_key", "season", "week"])
    df["games_played"] = (
        is_regular.loc[df.index].astype(int).groupby([df["_games_key"], df["season"]]).cumsum()
    )
    df = df.drop(columns=["_games_key"])

    # Synthetic red_zone_touches stays as the fallback. If pbp_rz provided,
    # _merge_red_zone_from_pbp overrides it with the real count.
    df["red_zone_touches"] = (df["rushing_attempts"] * 0.15 + df["receptions"] * 0.1).round(2)
    df = _merge_red_zone_from_pbp(df, pbp_rz if pbp_rz is not None else pd.DataFrame())
    df = _compute_actual_game_script(df, schedule=schedule, pbp=pbp_rz)
    df["usage_delta"] = 0.02
    df["age_curve"] = 1.0
    df["oc_change"] = 0
    df["injury_recovery"] = 0
    df["preseason_buzz"] = 0.5
    df["age_squared"] = df["age"] ** 2
    df["injury_games_missed"] = 0.0
    df["team_context_flag"] = df["targets"].apply(lambda t: "HIGH" if t >= 8 else "NEUTRAL")
    df["breakout_percentile"] = (df["target_share"] * 2).clip(0, 1)

    timestamp = datetime.now(timezone.utc).isoformat()
    df["created_at"] = timestamp
    df["updated_at"] = timestamp

    # Select final columns - match MySQL schema exactly
    final_cols = [
        "player_id",
        "gsis_id",
        "season",
        "week",
        "name",
        "team",
        "position",
        "age",
        "games_played",
        "snap_count",
        "snap_percentage",
        "rushing_yards",
        "rushing_attempts",
        "passing_yards",
        "passing_attempts",
        "receiving_yards",
        "receptions",
        "targets",
        "passing_tds",
        "rushing_tds",
        "receiving_tds",
        "red_zone_touches",
        "target_share",
        "air_yards",
        "yac_yards",
        "game_script",
        "created_at",
        "updated_at",
    ]

    result = df[final_cols].copy()
    logger.info(f"Transformed {len(result)} rows for player_stats_enhanced")
    return result


def purge_unscoped_player_stats(seasons: Sequence[int]) -> int:
    """Delete leftover rows whose team never canonicalized.

    Re-ingest writes a new ``TEAM_``-scoped ``player_id``, so ``INSERT OR REPLACE``
    cannot replace an orphan such as ``m_stafford`` from the pre-``LA``→``LAR``
    ingest. Empty team is never valid for skill stats and those rows also lack
    ``gsis_id``, so 2026 roster history joins miss the entire club.
    """
    unique_seasons = list(dict.fromkeys(int(season) for season in seasons))
    if not unique_seasons:
        return 0
    placeholders = ", ".join(["?"] * len(unique_seasons))
    deleted = execute(
        f"""
        DELETE FROM player_stats_enhanced
        WHERE season IN ({placeholders})
          AND (team IS NULL OR TRIM(team) = '')
        """,
        params=tuple(unique_seasons),
    )
    if deleted:
        logger.info(
            "Purged %s unscoped player-stat rows for seasons %s",
            deleted,
            unique_seasons,
        )
    return int(deleted)


def upsert_player_stats(df: pd.DataFrame) -> int:
    """Upsert player stats to database (SQLite or MySQL)."""
    if df.empty:
        return 0

    logger.info(f"Upserting {len(df)} rows to player_stats_enhanced...")

    with get_connection() as conn:
        cols = list(df.columns)
        col_list = ", ".join(cols)

        is_sqlite = is_sqlite_connection(conn)
        placeholders = ", ".join(["?"] * len(cols))

        if is_sqlite:
            # SQLite: use INSERT OR REPLACE
            sql = (
                f"INSERT OR REPLACE INTO player_stats_enhanced ({col_list}) VALUES ({placeholders})"
            )
        else:
            # MySQL: use ON DUPLICATE KEY UPDATE
            update_clause = ", ".join(
                [f"{c} = VALUES({c})" for c in cols if c not in ("player_id", "season", "week")]
            )
            sql = f"""
                INSERT INTO player_stats_enhanced ({col_list})
                VALUES ({placeholders})
                ON DUPLICATE KEY UPDATE {update_clause}
            """

        # Convert pandas NA / NaN to None so DB drivers bind NULL.
        df_for_insert = df.astype(object).where(df.notna(), None)
        rows = [tuple(row) for row in df_for_insert.values]
        executemany(sql, rows, conn=conn)
        conn.commit()

        inserted = len(rows)
        logger.info(f"Upserted {inserted} rows")
        return inserted


GAME_TYPES_KEPT = frozenset({"REG", "WC", "DIV", "CON", "SB", "POST"})


def create_games_from_schedule(
    schedule: pd.DataFrame, through_week: int, *, through_week_season: Optional[int] = None
) -> pd.DataFrame:
    """Normalize published nflverse schedule rows for the ``games`` table.

    ``through_week`` caps every season unless ``through_week_season`` names
    the one season it applies to; the others then keep weeks 1-22.
    """
    required = {"season", "week", "home_team", "away_team", "gameday"}
    if schedule is None or schedule.empty:
        return pd.DataFrame(columns=GAME_COLUMNS)
    missing = required - set(schedule.columns)
    if missing:
        raise ValueError(f"Schedule data is missing required columns: {sorted(missing)}")

    games = schedule.copy()
    if "game_type" in games.columns:
        # nflverse labels playoff rounds WC/DIV/CON/SB, never "POST"; filtering
        # on POST alone left every postseason week without a games row, so its
        # odds had no kickoff to resolve against. Preseason stays out.
        games = games[games["game_type"].isin(GAME_TYPES_KEPT)].copy()
    games["week"] = pd.to_numeric(games["week"], errors="coerce")
    week_cap = pd.Series(through_week, index=games.index)
    if through_week_season is not None:
        seasons = pd.to_numeric(games["season"], errors="coerce")
        week_cap = week_cap.where(seasons == through_week_season, 22)
    games = games[(games["week"] >= 1) & (games["week"] <= week_cap)].copy()
    games = games.dropna(subset=["season", "week", "home_team", "away_team", "gameday"])
    if games.empty:
        return pd.DataFrame(columns=GAME_COLUMNS)

    games["season"] = pd.to_numeric(games["season"], errors="raise").astype(int)
    games["week"] = games["week"].astype(int)
    games["home_team"] = games["home_team"].apply(canonicalize_team)
    games["away_team"] = games["away_team"].apply(canonicalize_team)
    invalid_teams = (games["home_team"] == "") | (games["away_team"] == "")
    if invalid_teams.any():
        raise ValueError("Schedule data contains invalid home or away team codes")
    game_dates = pd.to_datetime(games["gameday"], errors="coerce")
    if game_dates.isna().any():
        raise ValueError("Schedule data contains invalid gameday values")
    games["game_date"] = game_dates.dt.strftime("%Y-%m-%d")

    if "game_id" not in games.columns:
        games["game_id"] = pd.NA
    generated_ids = games.apply(
        lambda row: (f"{row['season']}_W{row['week']}_{row['away_team']}_at_{row['home_team']}"),
        axis=1,
    )
    games["game_id"] = games["game_id"].where(games["game_id"].notna(), generated_ids)

    datetime_col = next(
        (name for name in ("start_time", "game_datetime", "datetime") if name in games.columns),
        None,
    )
    if datetime_col:
        kickoff = pd.to_datetime(games[datetime_col], errors="coerce", utc=True)
        games["kickoff_utc"] = kickoff.map(
            lambda value: value.isoformat() if pd.notna(value) else None
        )
    elif "gametime" in games.columns:
        gametimes = games["gametime"].fillna("").astype(str).str.strip()
        kickoff = pd.to_datetime(
            (games["game_date"] + " " + gametimes).where(gametimes != ""), errors="coerce"
        )
        kickoff = kickoff.dt.tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="NaT"
        ).dt.tz_convert("UTC")
        games["kickoff_utc"] = kickoff.map(
            lambda value: value.isoformat() if pd.notna(value) else None
        )
    else:
        games["kickoff_utc"] = None

    venue_col = next((name for name in ("stadium", "venue") if name in games.columns), None)
    games["venue"] = games[venue_col] if venue_col else None

    # Market and conditions ride along on the same rows already in hand.
    # extract_game_context tolerates columns an older season omits, so a
    # feed missing `wind` yields a null column rather than failing the ingest.
    context = extract_game_context(games)
    for column in CONTEXT_COLUMNS:
        if column in GAME_COLUMNS:
            games[column] = context[column]

    return (
        games[list(GAME_COLUMNS)]
        .drop_duplicates(subset=["game_id"], keep="last")
        .reset_index(drop=True)
    )


def upsert_games(games: pd.DataFrame) -> int:
    """Upsert normalized schedule context into the cross-backend games table."""
    if games.empty:
        return 0

    missing = set(GAME_COLUMNS) - set(games.columns)
    if missing:
        raise ValueError(f"Games data is missing required columns: {sorted(missing)}")
    games = games[list(GAME_COLUMNS)]
    columns = list(GAME_COLUMNS)
    placeholders = ", ".join(["?"] * len(columns))
    update_columns = [column for column in columns if column != "game_id"]
    with get_connection() as conn:
        is_sqlite = is_sqlite_connection(conn)
        if is_sqlite:
            updates = ", ".join(f"{column} = excluded.{column}" for column in update_columns)
            sql = (
                f"INSERT INTO games ({', '.join(columns)}) VALUES ({placeholders}) "
                f"ON CONFLICT(game_id) DO UPDATE SET {updates}"
            )
        else:
            updates = ", ".join(f"{column} = VALUES({column})" for column in update_columns)
            sql = (
                f"INSERT INTO games ({', '.join(columns)}) VALUES ({placeholders}) "
                f"ON DUPLICATE KEY UPDATE {updates}"
            )
        rows = list(
            games.astype(object).where(games.notna(), None).itertuples(index=False, name=None)
        )
        executemany(sql, rows, conn=conn)
        conn.commit()
    return len(rows)


def upsert_roster_players(rosters: pd.DataFrame) -> int:
    """Seed ``player_dim`` from a published roster before weekly stats exist."""
    if rosters is None or rosters.empty:
        return 0

    required = {"gsis_id", "position", "team", "season"}
    name_col = next(
        (name for name in ("full_name", "player_name", "football_name") if name in rosters.columns),
        None,
    )
    missing = required - set(rosters.columns)
    if missing or not name_col:
        missing_columns = sorted(missing | ({"player_name"} if not name_col else set()))
        raise ValueError(f"Roster data is missing required columns: {missing_columns}")

    source_columns = ["gsis_id", name_col, "position", "team", "season"]
    if "status" in rosters.columns:
        source_columns.append("status")
    if "week" in rosters.columns:
        source_columns.append("week")
    players = rosters[source_columns].copy()
    players = players.rename(
        columns={
            name_col: "player_name",
            "season": "last_season",
            "status": "roster_status",
            "week": "roster_week",
        }
    )
    if "roster_status" not in players.columns:
        players["roster_status"] = None
    if "roster_week" not in players.columns:
        players["roster_week"] = 0
    players = players.dropna(subset=["gsis_id", "player_name", "position", "team", "last_season"])
    players["team"] = players["team"].apply(canonicalize_team)
    players = players[players["team"] != ""].copy()
    players["player_id"] = players.apply(
        lambda row: make_player_id(row["player_name"], row["team"]), axis=1
    )
    players = players[players["player_id"] != ""].copy()
    if players.empty:
        raise ValueError("Roster data contains no usable player identities")
    players["last_season"] = pd.to_numeric(players["last_season"], errors="coerce")
    players = players.dropna(subset=["last_season"])
    players["last_season"] = players["last_season"].astype(int)
    players["roster_week"] = (
        pd.to_numeric(players["roster_week"], errors="coerce").fillna(0).astype(int)
    )
    players = players.sort_values(["last_season", "roster_week"]).drop_duplicates(
        ["last_season", "gsis_id"], keep="last"
    )
    players["updated_at"] = datetime.now(timezone.utc).isoformat()
    dim_players = players.sort_values(["last_season", "roster_week"]).drop_duplicates(
        "gsis_id", keep="last"
    )
    dim_players = dim_players.copy()
    dim_players["last_week"] = 0
    columns = [
        "player_id",
        "gsis_id",
        "player_name",
        "position",
        "team",
        "last_season",
        "last_week",
        "updated_at",
    ]
    with get_connection() as conn:
        is_sqlite = is_sqlite_connection(conn)
        placeholders = ", ".join(["?"] * len(columns))
        if is_sqlite:
            sql = f"""
                INSERT INTO player_dim ({', '.join(columns)}) VALUES ({placeholders})
                ON CONFLICT(player_id) DO UPDATE SET
                    gsis_id = CASE WHEN excluded.last_season >= player_dim.last_season
                        THEN excluded.gsis_id ELSE player_dim.gsis_id END,
                    player_name = CASE WHEN excluded.last_season >= player_dim.last_season
                        THEN excluded.player_name ELSE player_dim.player_name END,
                    position = CASE WHEN excluded.last_season >= player_dim.last_season
                        THEN excluded.position ELSE player_dim.position END,
                    team = CASE WHEN excluded.last_season >= player_dim.last_season
                        THEN excluded.team ELSE player_dim.team END,
                    last_week = CASE WHEN excluded.last_season > player_dim.last_season
                        THEN 0 ELSE player_dim.last_week END,
                    last_season = MAX(player_dim.last_season, excluded.last_season),
                    updated_at = CASE WHEN excluded.last_season >= player_dim.last_season
                        THEN excluded.updated_at ELSE player_dim.updated_at END
            """
        else:
            sql = f"""
                INSERT INTO player_dim ({', '.join(columns)}) VALUES ({placeholders})
                ON DUPLICATE KEY UPDATE
                    gsis_id = IF(VALUES(last_season) >= last_season,
                        VALUES(gsis_id), gsis_id),
                    player_name = IF(VALUES(last_season) >= last_season,
                        VALUES(player_name), player_name),
                    position = IF(VALUES(last_season) >= last_season,
                        VALUES(position), position),
                    team = IF(VALUES(last_season) >= last_season, VALUES(team), team),
                    last_week = IF(VALUES(last_season) > last_season, 0, last_week),
                    updated_at = IF(VALUES(last_season) >= last_season,
                        VALUES(updated_at), updated_at),
                    last_season = GREATEST(last_season, VALUES(last_season))
            """
        rows = list(
            dim_players[columns]
            .astype(object)
            .where(dim_players[columns].notna(), None)
            .itertuples(index=False, name=None)
        )
        executemany(sql, rows, conn=conn)

        roster_columns = [
            "last_season",
            "gsis_id",
            "player_id",
            "player_name",
            "team",
            "position",
            "roster_status",
            "roster_week",
            "updated_at",
        ]
        roster_rows = list(
            players[roster_columns]
            .astype(object)
            .where(players[roster_columns].notna(), None)
            .itertuples(index=False, name=None)
        )
        roster_placeholders = ", ".join(["?"] * len(roster_columns))
        if is_sqlite:
            roster_sql = f"""
                INSERT INTO nfl_roster_players
                    (season, gsis_id, player_id, player_name, team, position, roster_status,
                     roster_week, updated_at)
                VALUES ({roster_placeholders})
                ON CONFLICT(season, gsis_id) DO UPDATE SET
                    player_id = excluded.player_id,
                    player_name = excluded.player_name,
                    team = excluded.team,
                    position = excluded.position,
                    roster_status = excluded.roster_status,
                    roster_week = excluded.roster_week,
                    updated_at = excluded.updated_at
            """
        else:
            roster_sql = f"""
                INSERT INTO nfl_roster_players
                    (season, gsis_id, player_id, player_name, team, position, roster_status,
                     roster_week, updated_at)
                VALUES ({roster_placeholders})
                ON DUPLICATE KEY UPDATE
                    player_id = VALUES(player_id),
                    player_name = VALUES(player_name),
                    team = VALUES(team),
                    position = VALUES(position),
                    roster_status = VALUES(roster_status),
                    roster_week = VALUES(roster_week),
                    updated_at = VALUES(updated_at)
            """
        executemany(roster_sql, roster_rows, conn=conn)
        for roster_season, season_players in players.groupby("last_season"):
            team_count = season_players["team"].nunique()
            minimum_team_size = int(season_players.groupby("team")["gsis_id"].nunique().min())
            existing_row = fetchone(
                "SELECT COUNT(*) FROM nfl_roster_players WHERE season = ?",
                params=(int(roster_season),),
                conn=conn,
            )
            existing_count = int(existing_row[0]) if existing_row else 0
            incoming_count = int(season_players["gsis_id"].nunique())
            retains_existing_snapshot = (
                existing_count == 0
                or incoming_count >= existing_count * MIN_EXISTING_ROSTER_RETENTION
            )
            authoritative = (
                team_count == NFL_TEAM_COUNT
                and minimum_team_size >= MIN_PLAYERS_PER_TEAM_FOR_AUTHORITATIVE_ROSTER
                and retains_existing_snapshot
            )
            if not authoritative:
                logger.warning(
                    "Skipping stale-roster pruning for %s: teams=%s, minimum_team_size=%s, "
                    "incoming=%s, existing=%s",
                    roster_season,
                    team_count,
                    minimum_team_size,
                    incoming_count,
                    existing_count,
                )
                continue
            current_gsis_ids = season_players["gsis_id"].astype(str).unique().tolist()
            id_placeholders = ", ".join(["?"] * len(current_gsis_ids))
            execute(
                f"""
                DELETE FROM nfl_roster_players
                WHERE season = ? AND gsis_id NOT IN ({id_placeholders})
                """,
                params=(int(roster_season), *current_gsis_ids),
                conn=conn,
            )
        conn.commit()
    return len(rows)


CONTEXT_SNAPSHOT_COLUMNS = (
    "season",
    "week",
    "gsis_id",
    "player_id",
    "team",
    "position",
    "roster_status",
    "depth_position",
    "depth_rank",
    "is_starter",
    "injury_status",
    "practice_status",
    "primary_injury",
    "injury_report_week",
    "expected_snap_count",
    "expected_snap_percentage",
    "expected_rushing_attempts",
    "expected_targets",
    "expected_passing_attempts",
    "expected_target_share",
    "expected_air_yards",
    "expected_yac_yards",
    "expected_red_zone_touches",
    "expected_game_script",
    "is_rookie",
    "is_new_team",
    "uncertainty_multiplier",
    "prior_source",
    "source_updated_at",
    "captured_at",
)


# Offensive skill slots on the nflverse depth chart. Special-teams slots
# (KR/PR/H) also carry a pos_rank and must not decide a player's offensive role.
SKILL_DEPTH_POSITIONS = frozenset({"QB", "RB", "WR", "TE", "FB"})

# A game whose snap share is under this fraction of the player's own recent
# median is a partial game (week-18 rest, early injury exit, blowout pull).
# 0.6 rather than 0.5: Dak Prescott's 2025 week-18 rest half was 51% of a 100%
# median and CeeDee Lamb's 45% of 85%, both of which 0.5 keeps.
PARTIAL_GAME_SNAP_RATIO = 0.6
PARTIAL_GAME_MEDIAN_WINDOW = 8
PARTIAL_GAME_MIN_MEDIAN_SNAP = 60.0

# Statuses that take a player off the game-day depth chart. Doubtful counts:
# the club plans around the next player up.
UNAVAILABLE_INJURY_STATUSES = frozenset({"OUT", "INJURED RESERVE", "IR", "DOUBTFUL"})
AVAILABLE_ROSTER_STATUSES = frozenset({"ACT"})


def regular_season_last_week(season: int) -> int:
    """Last regular-season week number: 18 from 2021 on, 17 before."""
    return 18 if int(season) >= 2021 else 17


def _is_regular_season_week(seasons: pd.Series, weeks: pd.Series) -> pd.Series:
    season_values = pd.to_numeric(seasons, errors="coerce")
    week_values = pd.to_numeric(weeks, errors="coerce")
    last_week = season_values.map(
        lambda value: regular_season_last_week(int(value)) if pd.notna(value) else 0
    )
    return week_values.notna() & (week_values >= 1) & (week_values <= last_week)


def _volume_history(player_history: pd.DataFrame) -> pd.DataFrame:
    """Return the games that represent a player's normal workload.

    Postseason weeks and partial games (week-18 rest, an early exit) drag the
    short EWM toward zero, so a week-1 prior built from them undershoots a
    starter's real volume. Rows without measured snaps are kept: an unmatched
    snap merge stores 0, and dropping those would erase whole careers. Falls
    back to the unfiltered history rather than to the position prior.
    """
    if player_history.empty:
        return player_history
    regular = player_history[
        _is_regular_season_week(player_history["season"], player_history["week"])
    ]
    if not regular.empty and "snap_percentage" in regular.columns:
        snaps = pd.to_numeric(regular["snap_percentage"], errors="coerce")
        measured = snaps > 0
        recent = snaps[measured].tail(PARTIAL_GAME_MEDIAN_WINDOW)
        # Only an every-down player has a "partial" game: a rotational back's
        # low-snap week is ordinary variance, and dropping it inflates his prior.
        if not recent.empty and float(recent.median()) >= PARTIAL_GAME_MIN_MEDIAN_SNAP:
            partial = measured & (snaps < PARTIAL_GAME_SNAP_RATIO * float(recent.median()))
            regular = regular[~partial]
    return regular if not regular.empty else player_history


def _latest_ewm(history: pd.DataFrame, column: str, default: float) -> float:
    if history.empty or column not in history.columns:
        return default
    values = pd.to_numeric(history[column], errors="coerce").dropna().tail(6)
    if values.empty:
        return default
    return float(values.ewm(span=3, min_periods=1).mean().iloc[-1])


def _depth_factor(depth_rank: Optional[int]) -> float:
    if depth_rank is None:
        return 1.0
    return {1: 1.0, 2: 0.70, 3: 0.45}.get(depth_rank, 0.25)


def _availability_adjustment(
    injury_status: Optional[str], practice_status: Optional[str]
) -> tuple[float, float]:
    report = (injury_status or "").strip().upper()
    practice = (practice_status or "").strip().upper()
    if report in {"OUT", "INJURED RESERVE", "IR"}:
        return 0.0, 2.0
    if report == "DOUBTFUL":
        return 0.25, 1.65
    if report == "QUESTIONABLE":
        return 0.75, 1.30
    if "DID NOT PARTICIPATE" in practice:
        return 0.65, 1.35
    if "LIMITED" in practice:
        return 0.90, 1.15
    return 1.0, 1.0


def _optional_int(value: Any) -> Optional[int]:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(number) else int(number)


def _effective_depth_ranks(
    base: pd.DataFrame,
    depth_by_player: dict[tuple[int, str], dict[str, Any]],
    injury_by_player: dict[tuple[int, str], dict[str, Any]],
    status_col: str,
    target_week: int,
) -> dict[tuple[int, str], int]:
    """Re-rank each depth-chart slot around players who are unavailable this week.

    nflverse charts often still list an Out or reserve-listed starter at rank
    1, which left the real starter at rank 2 (2025: 58 of 533 starting-QB
    games). An available player moves up one rank for every unavailable player
    listed above him at the same (season, team, position). nflverse pos_rank
    counts across the whole position, not per slot (WR ranks run 1..n over the
    X/Z/slot columns), so the slot is not part of the key. An unavailable
    player keeps his chart rank. Only evidence of absence promotes anyone: a
    slot whose rank-1 player is simply missing from the feeds stays as charted.
    Unavailable means a target-week report of Out/IR/Doubtful or a roster
    status other than active.
    """
    roster_by_key = {
        (int(row["season"]), str(row["gsis_id"])): row for _, row in base.iterrows()
    }

    def _clean(value: Any) -> str:
        return "" if value is None or pd.isna(value) else str(value).strip().upper()

    entries: list[dict[str, Any]] = []
    for key, depth_row in depth_by_player.items():
        raw_rank = pd.to_numeric(pd.Series([depth_row.get("pos_rank")]), errors="coerce").iloc[0]
        if pd.isna(raw_rank):
            continue
        roster_row = roster_by_key.get(key)
        chart_team = _clean(depth_row.get("team")) or _clean(depth_row.get("club_code"))
        team = canonicalize_team(chart_team) if chart_team else ""
        if not team and roster_row is not None:
            team = str(roster_row["team"])
        slot_position = _clean(depth_row.get("pos_abb")) or _clean(depth_row.get("position"))
        injury_row = injury_by_player.get(key, {})
        # A status carried from last week's report is a guess, not evidence of absence.
        report = (
            _clean(injury_row.get("report_status"))
            if _optional_int(injury_row.get("week")) == target_week
            else ""
        )
        status = _clean(roster_row.get(status_col)) if roster_row is not None else ""
        entries.append(
            {
                "key": key,
                "group": (key[0], team, slot_position),
                "raw_rank": int(raw_rank),
                "available": report not in UNAVAILABLE_INJURY_STATUSES
                and (not status or status in AVAILABLE_ROSTER_STATUSES),
            }
        )

    unavailable_ranks: dict[tuple[Any, ...], list[int]] = {}
    for entry in entries:
        if not entry["available"]:
            unavailable_ranks.setdefault(entry["group"], []).append(entry["raw_rank"])

    effective: dict[tuple[int, str], int] = {}
    for entry in entries:
        rank = entry["raw_rank"]
        if entry["available"]:
            ahead = sum(other < rank for other in unavailable_ranks.get(entry["group"], []))
            rank = max(1, rank - ahead)
        effective[entry["key"]] = rank
    return effective


def build_player_context_snapshots(
    rosters: pd.DataFrame,
    depth_charts: pd.DataFrame,
    injuries: pd.DataFrame,
    history: pd.DataFrame,
    *,
    target_week: int,
    target_cutoffs: Optional[dict[int, str]] = None,
    captured_at: Optional[str] = None,
    schedule: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build causal roster-role and availability snapshots for one week."""
    if rosters is None or rosters.empty:
        return pd.DataFrame(columns=CONTEXT_SNAPSHOT_COLUMNS)
    if not 1 <= target_week <= 22:
        raise ValueError("target_week must be between 1 and 22")

    name_col = next(
        (name for name in ("full_name", "player_name", "football_name") if name in rosters),
        None,
    )
    required = {"season", "gsis_id", "team", "position"}
    if not name_col or not required.issubset(rosters.columns):
        raise ValueError("Roster context is missing identity columns")

    base = rosters.copy()
    if "week" in base.columns:
        roster_weeks = pd.to_numeric(base["week"], errors="coerce").fillna(0).astype(int)
        base = base[roster_weeks <= target_week].copy()
        base["_roster_week"] = roster_weeks[roster_weeks <= target_week]
    else:
        base["_roster_week"] = 0
    base = base.dropna(subset=["gsis_id", name_col, "team", "position", "season"])
    base["gsis_id"] = base["gsis_id"].astype(str).str.strip()
    base = base[base["gsis_id"] != ""].copy()
    base["team"] = base["team"].apply(canonicalize_team)
    base = base[base["team"] != ""].copy()
    base = base.sort_values(["season", "_roster_week"]).drop_duplicates(
        ["season", "gsis_id"], keep="last"
    )

    depth_by_player: dict[tuple[int, str], dict[str, Any]] = {}
    if depth_charts is not None and not depth_charts.empty and "gsis_id" in depth_charts:
        depth = depth_charts.copy()
        if "season" not in depth.columns:
            raise ValueError("Depth chart context must include season")
        depth = depth.dropna(subset=["season", "gsis_id"])
        # Only offensive skill slots define a role; a KR/PR rank-2 row must not
        # demote a starting RB or WR.
        slot = pd.Series(pd.NA, index=depth.index, dtype=object)
        for slot_col in ("pos_abb", "position"):
            if slot_col in depth.columns:
                slot = slot.fillna(depth[slot_col])
        if slot.notna().any():
            depth = depth[slot.astype(str).str.strip().str.upper().isin(SKILL_DEPTH_POSITIONS)]
        if "dt" in depth.columns:
            depth["_depth_as_of"] = pd.to_datetime(depth["dt"], errors="coerce", utc=True)
            if target_cutoffs:
                cutoff_by_row = pd.to_datetime(
                    depth["season"].map(target_cutoffs), errors="coerce", utc=True
                )
                # A season with no known kickoff has no causal bound; its chart
                # can run into the offseason (2025 rows are dated March 2026),
                # so keeping every row would leak later moves into the week.
                depth = depth[
                    cutoff_by_row.notna()
                    & depth["_depth_as_of"].notna()
                    & (depth["_depth_as_of"] < cutoff_by_row)
                ]
            # Keep only the player's latest chart, then his best skill slot on it.
            latest_as_of = depth.groupby(["season", "gsis_id"])["_depth_as_of"].transform("max")
            depth = depth[latest_as_of.isna() | (depth["_depth_as_of"] == latest_as_of)]
        sort_cols = ["season", "gsis_id"]
        depth = depth.copy()
        depth["_raw_rank"] = (
            pd.to_numeric(depth["pos_rank"], errors="coerce")
            if "pos_rank" in depth.columns
            else float("nan")
        )
        sort_cols.append("_raw_rank")
        if "pos_slot" in depth.columns:
            depth["_raw_slot"] = pd.to_numeric(depth["pos_slot"], errors="coerce")
            sort_cols.append("_raw_slot")
        depth = depth.sort_values(sort_cols, kind="mergesort", na_position="last").drop_duplicates(
            ["season", "gsis_id"], keep="first"
        )
        depth_by_player = {
            (int(row["season"]), str(row["gsis_id"])): row.to_dict() for _, row in depth.iterrows()
        }

    injury_by_player: dict[tuple[int, str], dict[str, Any]] = {}
    if injuries is not None and not injuries.empty and "gsis_id" in injuries:
        injury = injuries.copy()
        injury["week"] = pd.to_numeric(injury["week"], errors="coerce").fillna(0).astype(int)
        target_rows = injury["week"] == target_week
        if "team" in injury.columns:
            # Clubs must list every player who is limited or out, so once a club files its report
            # for the target week, a player missing from it has been cleared. Until it files, last
            # week's status is the best guess -- last week's only: nflverse lists only listed
            # players, so an older row says nothing about a player every later report left off
            # (carrying the last row ever filed kept week-3 Outs on players playing in week 12).
            # ``injury_report_week`` records which report a status came from, and only a
            # target-week report rules a player out or promotes his backup. Players moved to
            # injured reserve drop off the report too, but the roster marks them reserve and they
            # get no projection.
            club_week = pd.MultiIndex.from_frame(injury[["season", "team"]])
            filed = club_week[target_rows.to_numpy()]
            carried = (injury["week"] == target_week - 1) & ~club_week.isin(filed)
            injury = injury[target_rows | carried]
        else:
            # With no club column there is no telling who has filed, so nothing carries forward.
            injury = injury[target_rows]
        injury = injury.dropna(subset=["season", "gsis_id"]).sort_values("week")
        injury = injury.drop_duplicates(["season", "gsis_id"], keep="last")
        injury_by_player = {
            (int(row["season"]), str(row["gsis_id"])): row.to_dict() for _, row in injury.iterrows()
        }

    history = history.copy() if history is not None else pd.DataFrame()
    history_by_player: dict[str, pd.DataFrame] = {}
    if not history.empty:
        history = history.dropna(subset=["gsis_id", "season", "week"])
        history["gsis_id"] = history["gsis_id"].astype(str)
        history["season"] = pd.to_numeric(history["season"], errors="raise").astype(int)
        history["week"] = pd.to_numeric(history["week"], errors="raise").astype(int)
        history = history.sort_values(["gsis_id", "season", "week"])
        history_by_player = {
            str(player_id): group for player_id, group in history.groupby("gsis_id", sort=False)
        }

    captured = captured_at or datetime.now(timezone.utc).isoformat()
    expected_script_by_team: dict[tuple[int, str], float] = {}
    if schedule is not None and not schedule.empty:
        sched_cols = {"season", "home_team", "away_team", "spread_line"}
        if sched_cols.issubset(schedule.columns):
            for s_row in schedule.itertuples(index=False):
                s_dict = s_row._asdict() if hasattr(s_row, "_asdict") else dict(zip(schedule.columns, s_row))
                s_season = s_dict.get("season")
                s_home = s_dict.get("home_team")
                s_away = s_dict.get("away_team")
                s_spread = home_favored_by(s_dict.get("spread_line"))
                if s_season is not None and s_home and s_away and s_spread is not None:
                    try:
                        season_int = int(s_season)
                        h_can = canonicalize_team(str(s_home))
                        a_can = canonicalize_team(str(s_away))
                        expected_script_by_team[(season_int, h_can)] = float(s_spread / 2.0)
                        expected_script_by_team[(season_int, a_can)] = float(-s_spread / 2.0)
                    except (TypeError, ValueError):
                        continue

    status_col = "status" if "status" in base.columns else "roster_status"
    effective_ranks = _effective_depth_ranks(
        base, depth_by_player, injury_by_player, status_col, target_week
    )
    records: list[dict[str, Any]] = []
    for _, roster_row in base.iterrows():
        season = int(roster_row["season"])
        gsis_id = str(roster_row["gsis_id"])
        team = str(roster_row["team"])
        position = str(roster_row["position"]).upper()
        prior = ROLE_PRIORS.get(position, ROLE_PRIORS["WR"])

        player_history = history_by_player.get(gsis_id, pd.DataFrame())
        if not player_history.empty:
            player_history = player_history[
                (player_history["season"] < season)
                | ((player_history["season"] == season) & (player_history["week"] < target_week))
            ].copy()

        latest_team = None
        if not player_history.empty and "team" in player_history.columns:
            latest_team = canonicalize_team(str(player_history.iloc[-1]["team"]))
        is_new_team = int(bool(latest_team and latest_team != team))
        years_exp = pd.to_numeric(pd.Series([roster_row.get("years_exp")]), errors="coerce").iloc[0]
        rookie_year = pd.to_numeric(
            pd.Series([roster_row.get("rookie_year")]), errors="coerce"
        ).iloc[0]
        is_rookie = int(
            (pd.notna(years_exp) and int(years_exp) == 0)
            or (pd.notna(rookie_year) and int(rookie_year) == season)
        )

        depth_row = depth_by_player.get((season, gsis_id), {})
        # Effective rank: the chart rank re-counted over players available
        # this week, so a QB2 behind an Out QB1 is the starter.
        depth_rank = effective_ranks.get((season, gsis_id))
        depth_position = depth_row.get("pos_abb") or depth_row.get("pos_name")
        role_factor = _depth_factor(depth_rank)

        injury_row = injury_by_player.get((season, gsis_id), {})
        injury_status = injury_row.get("report_status")
        practice_status = injury_row.get("practice_status")
        primary_injury = injury_row.get("report_primary_injury") or injury_row.get(
            "practice_primary_injury"
        )
        availability_factor, availability_uncertainty = _availability_adjustment(
            None if pd.isna(injury_status) else str(injury_status),
            None if pd.isna(practice_status) else str(practice_status),
        )

        new_team_factor = 0.85 if is_new_team else 1.0
        prior_source = "history"
        if player_history.empty:
            prior_source = "rookie_prior" if is_rookie else "position_prior"
        elif is_new_team:
            prior_source = "new_team_history"

        volume_history = _volume_history(player_history)

        def expected(column: str) -> float:
            # History already reflects role. Multiplying it by depth_rank
            # double-penalizes WR2/WR3s and drops them under usage floors.
            if volume_history.empty:
                value = prior[column] * role_factor
            else:
                value = _latest_ewm(volume_history, column, prior[column])
            return max(0.0, value * new_team_factor * availability_factor)

        expected_snap_percentage = expected("snap_percentage")
        uncertainty = availability_uncertainty
        if is_rookie:
            uncertainty *= 1.50
        elif player_history.empty:
            uncertainty *= 1.35
        if is_new_team:
            uncertainty *= 1.25

        roster_status = roster_row.get(status_col)
        source_updated_at = depth_row.get("dt") or captured
        records.append(
            {
                "season": season,
                "week": target_week,
                "gsis_id": gsis_id,
                "player_id": make_player_id(str(roster_row[name_col]), team),
                "team": team,
                "position": position,
                "roster_status": None if pd.isna(roster_status) else str(roster_status),
                "depth_position": None if pd.isna(depth_position) else str(depth_position),
                "depth_rank": depth_rank,
                "is_starter": int(depth_rank == 1),
                "injury_status": None if pd.isna(injury_status) else str(injury_status),
                "practice_status": None if pd.isna(practice_status) else str(practice_status),
                "primary_injury": None if pd.isna(primary_injury) else str(primary_injury),
                "injury_report_week": _optional_int(injury_row.get("week")),
                "expected_snap_count": expected_snap_percentage * 0.65,
                "expected_snap_percentage": expected_snap_percentage,
                "expected_rushing_attempts": expected("rushing_attempts"),
                "expected_targets": expected("targets"),
                "expected_passing_attempts": expected("passing_attempts"),
                "expected_target_share": expected("target_share"),
                "expected_air_yards": expected("air_yards"),
                "expected_yac_yards": expected("yac_yards"),
                "expected_red_zone_touches": expected("red_zone_touches"),
                "expected_game_script": expected_script_by_team.get((season, team), 0.0),
                "is_rookie": is_rookie,
                "is_new_team": is_new_team,
                "uncertainty_multiplier": max(1.0, uncertainty),
                "prior_source": prior_source,
                "source_updated_at": str(source_updated_at),
                "captured_at": captured,
            }
        )

    return pd.DataFrame.from_records(records, columns=CONTEXT_SNAPSHOT_COLUMNS)


def upsert_player_context_snapshots(snapshots: pd.DataFrame) -> int:
    """Persist week-versioned role and availability snapshots."""
    if snapshots is None or snapshots.empty:
        return 0
    missing = set(CONTEXT_SNAPSHOT_COLUMNS) - set(snapshots.columns)
    if missing:
        raise ValueError(f"Player context snapshots are missing columns: {sorted(missing)}")

    placeholders = ", ".join(["?"] * len(CONTEXT_SNAPSHOT_COLUMNS))
    update_columns = [
        column for column in CONTEXT_SNAPSHOT_COLUMNS if column not in {"season", "week", "gsis_id"}
    ]
    with get_connection() as conn:
        if is_sqlite_connection(conn):
            updates = ", ".join(f"{column} = excluded.{column}" for column in update_columns)
            sql = (
                f"INSERT INTO nfl_player_context_snapshots "
                f"({', '.join(CONTEXT_SNAPSHOT_COLUMNS)}) VALUES ({placeholders}) "
                f"ON CONFLICT(season, week, gsis_id) DO UPDATE SET {updates}"
            )
        else:
            updates = ", ".join(f"{column} = VALUES({column})" for column in update_columns)
            sql = (
                f"INSERT INTO nfl_player_context_snapshots "
                f"({', '.join(CONTEXT_SNAPSHOT_COLUMNS)}) VALUES ({placeholders}) "
                f"ON DUPLICATE KEY UPDATE {updates}"
            )
        values = snapshots[list(CONTEXT_SNAPSHOT_COLUMNS)].astype(object)
        rows = list(values.where(values.notna(), None).itertuples(index=False, name=None))
        executemany(sql, rows, conn=conn)
        conn.commit()
    return len(rows)


def load_snapshot_history() -> pd.DataFrame:
    """Every GSIS-linked stat row the snapshot builder reads role history from."""
    return read_dataframe("""
        SELECT gsis_id, season, week, team, snap_count, snap_percentage,
               rushing_attempts, targets, passing_attempts, target_share,
               air_yards, yac_yards, red_zone_touches
        FROM player_stats_enhanced
        WHERE gsis_id IS NOT NULL
        ORDER BY gsis_id, season, week
        """)


def refresh_player_context_snapshots(
    rosters: pd.DataFrame,
    depth_charts: pd.DataFrame,
    injuries: pd.DataFrame,
    *,
    through_week: int,
) -> int:
    """Persist causal roster context for the requested week only.

    Prior weeks are never reconstructed with today's capture timestamp; they
    remain immutable evidence for historical replay. The same holds inside the
    week: a team whose game has kicked off keeps the snapshot its pregame
    projections were built from, and every other team is refreshed.
    """
    if rosters is None or rosters.empty:
        return 0
    history = load_snapshot_history()
    games = read_dataframe(
        """
        SELECT season, home_team, away_team, spread_line, kickoff_utc
        FROM games
        WHERE week = ?
        """,
        params=(through_week,),
    )
    captured_at = datetime.now(timezone.utc).isoformat()
    captured_timestamp = pd.Timestamp(captured_at)
    # A run after Thursday night still owes Sunday's teams Friday's injury report and depth chart.
    # Depth charts are cut off at the next kickoff still to come, not the first of the week.
    started_teams: set[tuple[int, str]] = set()
    target_cutoffs: dict[int, str] = {}
    if not games.empty:
        kickoffs = games.assign(
            kickoff_utc=pd.to_datetime(games["kickoff_utc"], errors="coerce", utc=True)
        ).dropna(subset=["kickoff_utc"])
        for game in kickoffs[kickoffs["kickoff_utc"] <= captured_timestamp].itertuples():
            for team in (game.home_team, game.away_team):
                started_teams.add((int(game.season), canonicalize_team(str(team))))
        upcoming = kickoffs[kickoffs["kickoff_utc"] > captured_timestamp]
        target_cutoffs = {
            int(season): cutoff.isoformat()
            for season, cutoff in upcoming.groupby("season")["kickoff_utc"].min().items()
        }
    snapshots = build_player_context_snapshots(
        rosters,
        depth_charts,
        injuries,
        history,
        target_week=through_week,
        target_cutoffs=target_cutoffs,
        captured_at=captured_at,
        schedule=games,
    )
    if started_teams:
        keep = [
            (int(season), team) not in started_teams
            for season, team in zip(snapshots["season"], snapshots["team"])
        ]
        logger.info(
            "Keeping the stored week %s context for %s players whose game has started",
            through_week,
            len(keep) - sum(keep),
        )
        snapshots = snapshots.loc[keep]
    if snapshots.empty:
        logger.warning("No week %s context snapshots to write", through_week)
        return 0
    return upsert_player_context_snapshots(snapshots)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    current_season = nfl.get_current_season(roster=True)
    default_seasons = ",".join(
        str(season) for season in [*default_history_seasons(current_season), current_season]
    )
    parser = argparse.ArgumentParser(description="Ingest real NFL data")
    parser.add_argument(
        "--season", type=int, help="Single season to fetch (use --seasons for multiple)"
    )
    parser.add_argument(
        "--through-week",
        type=int,
        default=22,
        help=(
            "Last week of the newest requested season to ingest; earlier seasons are "
            "always ingested in full (default 22: everything published)"
        ),
    )
    parser.add_argument(
        "--seasons",
        type=str,
        default=default_seasons,
        help=f"Comma-separated seasons (default: {default_seasons})",
    )
    return parser.parse_args(argv)


def _refresh_context_and_log(
    rosters: pd.DataFrame,
    depth_charts: pd.DataFrame,
    injuries: pd.DataFrame,
    through_week: int,
) -> None:
    context_count = refresh_player_context_snapshots(
        rosters,
        depth_charts,
        injuries,
        through_week=through_week,
    )
    logger.info("Persisted %s player context snapshots", context_count)


def ingest_seasons(
    seasons: List[int], through_week: int = 18, stats_through_week: Optional[int] = None
) -> int:
    """Fetch, transform, and persist NFL player-week data for the requested seasons."""
    if not seasons:
        raise ValueError("At least one NFL season is required")
    if not 1 <= through_week <= 22:
        raise ValueError("through_week must be between 1 and 22")
    if stats_through_week is None:
        stats_through_week = through_week
    if not 0 <= stats_through_week <= through_week:
        raise ValueError("stats_through_week must be between 0 and through_week")

    logger.info("=== NFL Data Ingestion ===")
    logger.info("Seasons: %s, Through Week: %s", seasons, through_week)

    # Schedule and roster feeds are useful before the first weekly stat is published.
    rosters = fetch_rosters(seasons)
    weekly_rosters = fetch_weekly_rosters(seasons)
    depth_charts = fetch_depth_charts(seasons)
    injuries = fetch_injuries(seasons)
    schedule = fetch_schedules(seasons)
    # through_week scopes the newest season only. History seasons are always
    # complete; cutting them at the target week starved every prior of weeks 7+.
    target_season = max(seasons)
    games = create_games_from_schedule(
        schedule, through_week=through_week, through_week_season=target_season
    )
    game_count = upsert_games(games)
    roster_context = (
        pd.concat([rosters, weekly_rosters], ignore_index=True, sort=False)
        if not weekly_rosters.empty
        else rosters
    )
    roster_count = upsert_roster_players(roster_context)
    logger.info(
        "Persisted preseason context: %s games, %s roster players", game_count, roster_count
    )

    if stats_through_week == 0:
        logger.info("Skipping player-week ingestion before Week 1")
        _refresh_context_and_log(roster_context, depth_charts, injuries, through_week)
        return 0

    weekly = fetch_weekly_stats(seasons)
    if weekly.empty:
        logger.warning("No weekly player data is available for seasons %s yet", seasons)
        _refresh_context_and_log(roster_context, depth_charts, injuries, through_week)
        return 0
    if "week" not in weekly.columns:
        raise ValueError("NFL weekly player data is missing the required 'week' column")

    in_scope = weekly["week"] <= stats_through_week
    if "season" in weekly.columns:
        in_scope |= pd.to_numeric(weekly["season"], errors="coerce") != target_season
    weekly = weekly[in_scope]
    logger.info(
        "Filtered %s player stats to weeks 1-%s (earlier seasons complete): %s rows",
        target_season,
        stats_through_week,
        len(weekly),
    )
    if weekly.empty:
        logger.warning("No weekly player data exists through week %s", stats_through_week)
        _refresh_context_and_log(roster_context, depth_charts, injuries, through_week)
        return 0

    # Pull high-volume secondary feeds only after confirming player-week data exists.
    snaps = fetch_snap_counts(seasons)
    pbp_rz = fetch_pbp_red_zone(seasons)

    enhanced = transform_to_enhanced_stats(
        weekly,
        snaps,
        rosters=rosters,
        schedule=schedule,
        pbp_rz=pbp_rz,
    )
    if enhanced.empty:
        logger.warning("NFL transformation produced no player-week rows")
        _refresh_context_and_log(roster_context, depth_charts, injuries, through_week)
        return 0
    logger.info("=== Data Summary ===")
    logger.info("Total player-weeks: %s", len(enhanced))
    logger.info("Unique players: %s", enhanced["player_id"].nunique())
    logger.info("Positions: %s", enhanced["position"].value_counts().to_dict())
    logger.info("Weeks: %s", sorted(enhanced["week"].unique()))

    count = upsert_player_stats(enhanced)
    purge_unscoped_player_stats(seasons)
    _refresh_context_and_log(roster_context, depth_charts, injuries, through_week)
    logger.info("=== Ingestion Complete: %s player-weeks ===", count)
    return count


def backfill_game_script_and_expected_script(
    seasons: Optional[List[int]] = None,
    conn: Optional[Any] = None,
) -> dict[str, int]:
    """Backfill game_script in player_stats_enhanced and expected_game_script in snapshots.

    Uses stored games.spread_line for pregame expected script and schedule final
    scores for historical game_script.
    """
    snap_updates: list[tuple[float, int, int, str]] = []
    stat_updates: list[tuple[float, int, int, str]] = []

    # 1. Backfill expected_game_script in nfl_player_context_snapshots
    try:
        games_df = read_dataframe(
            "SELECT season, week, home_team, away_team, spread_line FROM games WHERE spread_line IS NOT NULL",
            conn=conn,
        )
        if not games_df.empty:
            spread_map: dict[tuple[int, int, str], float] = {}
            for row in games_df.itertuples(index=False):
                s = int(row.season)
                w = int(row.week)
                spr = home_favored_by(row.spread_line)
                if spr is not None:
                    h = canonicalize_team(str(row.home_team))
                    a = canonicalize_team(str(row.away_team))
                    spread_map[(s, w, h)] = float(spr / 2.0)
                    spread_map[(s, w, a)] = float(-spr / 2.0)

            # Query snapshots and player teams
            roster_map_df = read_dataframe(
                "SELECT DISTINCT season, gsis_id, team FROM nfl_roster_players",
                conn=conn,
            )
            roster_team_map = {
                (int(r.season), str(r.gsis_id)): canonicalize_team(str(r.team))
                for r in roster_map_df.itertuples(index=False)
            }
            snaps = read_dataframe(
                "SELECT DISTINCT season, week, gsis_id FROM nfl_player_context_snapshots WHERE expected_game_script = 0.0",
                conn=conn,
            )
            for row in snaps.itertuples(index=False):
                s = int(row.season)
                w = int(row.week)
                gid = str(row.gsis_id)
                team = roster_team_map.get((s, gid))
                if team and (s, w, team) in spread_map:
                    script_val = spread_map[(s, w, team)]
                    if script_val != 0.0:
                        snap_updates.append((script_val, s, w, gid))

            if snap_updates:
                executemany(
                    "UPDATE nfl_player_context_snapshots SET expected_game_script = ? WHERE season = ? AND week = ? AND gsis_id = ?",
                    snap_updates,
                    conn=conn,
                )
                logger.info("Backfilled %d nfl_player_context_snapshots with expected_game_script", len(snap_updates))
    except Exception as e:
        logger.warning("Failed backfilling expected_game_script: %s", e)

    # 2. Backfill game_script in player_stats_enhanced
    try:
        if not seasons:
            season_df = read_dataframe("SELECT DISTINCT season FROM player_stats_enhanced", conn=conn)
            seasons = [int(s) for s in season_df["season"].tolist()] if not season_df.empty else [2024, 2025]

        sched = fetch_schedules(seasons)
        if not sched.empty and {"season", "week", "home_team", "away_team", "home_score", "away_score"}.issubset(sched.columns):
            for row in sched.itertuples(index=False):
                row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(sched.columns, row))
                s = row_dict.get("season")
                w = row_dict.get("week")
                home = row_dict.get("home_team")
                away = row_dict.get("away_team")
                h_score = row_dict.get("home_score")
                a_score = row_dict.get("away_score")
                if s is None or w is None or not home or not away:
                    continue
                if pd.isna(h_score) or pd.isna(a_score):
                    continue
                try:
                    s_int = int(s)
                    w_int = int(w)
                    h_val = float(h_score)
                    a_val = float(a_score)
                except (TypeError, ValueError):
                    continue

                h_team = canonicalize_team(str(home))
                a_team = canonicalize_team(str(away))
                stat_updates.append((float((h_val - a_val) / 2.0), s_int, w_int, h_team))
                stat_updates.append((float((a_val - h_val) / 2.0), s_int, w_int, a_team))

            if stat_updates:
                executemany(
                    "UPDATE player_stats_enhanced SET game_script = ? WHERE season = ? AND week = ? AND team = ?",
                    stat_updates,
                    conn=conn,
                )
                logger.info("Backfilled %d team-week rows in player_stats_enhanced with game_script", len(stat_updates))
    except Exception as e:
        logger.warning("Failed backfilling game_script: %s", e)

    return {"snapshots_updated": len(snap_updates), "stats_updated": len(stat_updates)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.season:
        seasons = [args.season]
    else:
        seasons = [int(value.strip()) for value in args.seasons.split(",") if value.strip()]

    count = ingest_seasons(seasons, through_week=args.through_week)
    logger.info(f"Ingested {count} player stat rows")


if __name__ == "__main__":
    main()
