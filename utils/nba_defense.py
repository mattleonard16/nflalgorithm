"""Point-in-time opponent defense and pace features for NBA models.

``nba_team_defensive_stats`` holds snapshots of season-to-date team numbers.
``as_of_date`` is the last date whose games a snapshot may include: the ingest
queries NBA.com with ``date_to`` set to it, and a legacy snapshot stamped with
its ingest day includes at most that day's games.

A row dated D therefore reads the latest snapshot of the same season with
``as_of_date < D``, and never one that could contain game D or anything after
it. Each snapshot is z-scored across the teams in that snapshot (same season
and as_of_date), so normalization uses no later data either. A row with no
earlier snapshot gets 0.0, the league-average value, in training and
prediction alike.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from utils.db import read_dataframe

log = logging.getLogger(__name__)


def _season_for_dates(dates: pd.Series) -> pd.Series:
    return np.where(dates.dt.month >= 10, dates.dt.year, dates.dt.year - 1)


def load_defense_snapshots(columns: list[str], before: str | None = None) -> pd.DataFrame:
    """Load snapshots with the requested value columns, optionally capped.

    *before* keeps only snapshots with ``as_of_date < before``.
    """
    select = ", ".join(["team_abbreviation", "season", "as_of_date", *columns])
    sql = f"SELECT {select} FROM nba_team_defensive_stats"
    params: list = []
    if before is not None:
        sql += " WHERE as_of_date < ?"
        params.append(before)
    try:
        return read_dataframe(sql, params)
    except Exception as exc:
        log.debug("nba_team_defensive_stats unavailable: %s", exc)
        return pd.DataFrame(columns=["team_abbreviation", "season", "as_of_date", *columns])


def _zscore_within_snapshot(snaps: pd.DataFrame, col: str) -> pd.Series:
    grouped = snaps.groupby(["season", "as_of_date"])[col]
    mean = grouped.transform("mean")
    std = grouped.transform("std")
    z = (snaps[col] - mean) / std.where(std > 0)
    return z.fillna(0.0)


def attach_point_in_time(
    df: pd.DataFrame,
    columns: dict[str, str],
    *,
    team_col: str = "opponent",
    date_col: str = "game_date",
    before: str | None = None,
) -> pd.DataFrame:
    """Attach z-scored snapshot values strictly earlier than each row's date.

    *columns* maps a snapshot column to the output feature name, e.g.
    ``{"opp_pace": "opp_pace_normalized"}``. Returns a new DataFrame in the
    input's row order.
    """
    out = df.copy()
    snaps = load_defense_snapshots(list(columns), before=before)
    if snaps.empty or out.empty:
        for name in columns.values():
            out[name] = 0.0
        return out

    snaps = snaps.copy()
    for src in columns:
        snaps[src] = pd.to_numeric(snaps[src], errors="coerce")
    normalized = pd.DataFrame(
        {
            "_team": snaps["team_abbreviation"].astype(str),
            "_season": snaps["season"].astype(int),
            "_snap_date": pd.to_datetime(snaps["as_of_date"].astype(str).str[:10]),
        }
    )
    for src, name in columns.items():
        normalized[name] = _zscore_within_snapshot(snaps, src).to_numpy()
    normalized = normalized.drop_duplicates(subset=["_team", "_season", "_snap_date"], keep="last")
    normalized = normalized.sort_values("_snap_date")

    dates = pd.to_datetime(out[date_col])
    left = pd.DataFrame(
        {
            "_row": np.arange(len(out)),
            "_team": out[team_col].astype(str).to_numpy(),
            "_season": _season_for_dates(dates).astype(int),
            "_snap_date": dates.to_numpy(),
        }
    ).sort_values("_snap_date")
    merged = pd.merge_asof(
        left,
        normalized,
        on="_snap_date",
        by=["_team", "_season"],
        direction="backward",
        allow_exact_matches=False,
    ).sort_values("_row")

    out = out.drop(columns=[c for c in columns.values() if c in out.columns])
    for name in columns.values():
        out[name] = merged[name].fillna(0.0).to_numpy()
    return out
