"""NBA multi-market stat projection model.

Trains a GradientBoostingRegressor for each supported market (pts, reb, ast, fg3m)
on historical player game logs and writes per-player per-game projections to
nba_projections.

Usage:
    # Train a single market
    DB_BACKEND=sqlite SQLITE_DB_PATH=nfl_data.db uv run python models/nba/stat_model.py --train --market pts

    # Train all markets
    DB_BACKEND=sqlite SQLITE_DB_PATH=nfl_data.db uv run python models/nba/stat_model.py --train --market all

    # Predict for a single market
    DB_BACKEND=sqlite SQLITE_DB_PATH=nfl_data.db uv run python models/nba/stat_model.py --predict --market pts

    # Predict for all markets
    DB_BACKEND=sqlite SQLITE_DB_PATH=nfl_data.db uv run python models/nba/stat_model.py --predict --market all
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from sports.markets import get_sport
from models.nba.model_meta import model_saw_target_date, write_model_meta
from utils.db import executemany, read_dataframe
from utils.nba_defense import attach_point_in_time
from utils.nba_injury_adjustments import pregame_out_player_ids
from utils.nba_schedule import append_target_rows, get_slate, load_slate_players, season_for_date
from utils.nba_sigma import compute_player_sigma
from utils.nba_usage import compute_usage_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent

ROLLING_WINDOWS = [5, 10]
MIN_GAMES_FOR_PREDICTION = 5

# Market-specific primary stat columns used for rolling features
_MARKET_STATS: dict[str, list[str]] = {
    "pts": ["pts", "min", "fga"],
    "reb": ["reb", "min"],
    "ast": ["ast", "min"],
    "fg3m": ["fg3m", "fga"],
}
MODELED_MARKETS = tuple(_MARKET_STATS)
VALID_MARKETS = frozenset(MODELED_MARKETS)

_unregistered_markets = VALID_MARKETS - set(get_sport("nba").markets)
if _unregistered_markets:
    raise RuntimeError(
        f"NBA model markets missing from sport registry: {sorted(_unregistered_markets)}"
    )

# All stat columns needed across all markets (for DB query)
_ALL_STAT_COLS = sorted(
    {
        "player_id",
        "player_name",
        "team_abbreviation",
        "season",
        "game_id",
        "game_date",
        "matchup",
        "wl",
        "min",
        "pts",
        "reb",
        "ast",
        "fg3m",
        "fga",
    }
)


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------


def get_feature_cols(market: str) -> list[str]:
    """Return the ordered feature column list for a given market.

    For pts/reb/ast the model predicts per-minute rate, so min_last*_avg
    features are excluded (minutes prediction is handled by MinutesModel).
    For fg3m the model predicts raw counts and retains all original features.
    """
    if market not in VALID_MARKETS:
        raise ValueError(f"Unknown market '{market}'. Valid: {VALID_MARKETS}")
    stats = _MARKET_STATS[market]

    if market == "fg3m":
        # fg3m stays count-based with Poisson CDF — keep all features
        rolling_cols = [f"{stat}_last{w}_avg" for stat in stats for w in ROLLING_WINDOWS]
    else:
        # pts/reb/ast: predict per-minute rate; exclude min_last*_avg features
        rolling_cols = [
            f"{stat}_last{w}_avg" for stat in stats for w in ROLLING_WINDOWS if stat != "min"
        ]

    contextual_cols = [
        "home_game",
        "b2b",
        "days_rest",
        "opp_def_rating_normalized",
        "opp_pace_normalized",
        "opp_days_rest",
        "opp_b2b",
    ]
    usage_cols = ["fga_share", "min_share", "usage_delta"]
    return rolling_cols + contextual_cols + usage_cols


def _compute_team_rest_schedule(df: pd.DataFrame) -> pd.DataFrame:
    """Compute each team's days-of-rest per game from the full game log.

    Returns a DataFrame with columns [team_abbreviation, game_date,
    team_days_rest, team_b2b] — one row per unique (team, game_date).
    Uses shift(1) within each team so there is no lookahead.
    """
    # One row per team per game_date
    schedule = (
        df[["team_abbreviation", "game_date"]]
        .drop_duplicates()
        .sort_values(["team_abbreviation", "game_date"])
        .copy()
    )
    schedule["prev_date"] = schedule.groupby("team_abbreviation")["game_date"].shift(1)
    schedule["team_days_rest"] = (
        (schedule["game_date"] - schedule["prev_date"]).dt.days.fillna(3).clip(upper=7)
    )
    schedule["team_b2b"] = (schedule["team_days_rest"] <= 1).astype(int)
    return schedule[["team_abbreviation", "game_date", "team_days_rest", "team_b2b"]]


def _engineer_features(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """Add rolling and contextual features to a sorted game-log DataFrame.

    The DataFrame must contain all columns referenced by the given market.
    Rows are sorted by (player_id, game_date) ascending internally.
    """
    if market not in VALID_MARKETS:
        raise ValueError(f"Unknown market '{market}'. Valid: {VALID_MARKETS}")

    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    stats = _MARKET_STATS[market]
    for stat in stats:
        for window in ROLLING_WINDOWS:
            df[f"{stat}_last{window}_avg"] = df.groupby("player_id")[stat].transform(
                lambda s, w=window: s.shift(1).ewm(span=w, min_periods=1).mean()
            )

    # Home game flag: "TEAM vs. OPP" (home) or "TEAM @ OPP" (away)
    df["home_game"] = df["matchup"].str.contains("vs.", na=False).astype(int)

    # Opponent team abbreviation (last 3 chars of matchup)
    df["opponent"] = df["matchup"].str.strip().str[-3:]

    # Player rest
    df["prev_game_date"] = df.groupby("player_id")["game_date"].shift(1)
    df["days_rest"] = (df["game_date"] - df["prev_game_date"]).dt.days.fillna(3)
    df["days_rest"] = df["days_rest"].clip(lower=1, upper=7)
    df["b2b"] = (df["days_rest"] <= 1).astype(int)

    # Opponent rest differential: opponents on B2B allow ~2-3 extra pts.
    # Build team schedule then merge on opponent + game_date.
    team_rest = _compute_team_rest_schedule(df)
    opp_rest = team_rest.rename(
        columns={
            "team_abbreviation": "opponent",
            "team_days_rest": "opp_days_rest",
            "team_b2b": "opp_b2b",
        }
    )
    df = df.merge(opp_rest, on=["opponent", "game_date"], how="left")
    df["opp_days_rest"] = df["opp_days_rest"].fillna(3.0)
    df["opp_b2b"] = df["opp_b2b"].fillna(0).astype(int)

    # Usage features (fga_share, min_share, usage_delta)
    if "fga" in df.columns and "min" in df.columns:
        df = compute_usage_features(df)
        # compute_usage_features gives each row its *own* game's FGA and
        # minutes shares. As features those are the outcome (a player's share
        # of team minutes in the game being predicted), so lag them one game:
        # the share in the player's previous game, known before tipoff.
        for col in ("fga_share", "min_share"):
            df[col] = df.groupby("player_id")[col].shift(1)
    else:
        df["fga_share"] = 0.0
        df["min_share"] = 0.0
        df["usage_delta"] = 0.0

    return df


# Market -> defensive column mapping
_MARKET_DEF_COL: dict[str, str] = {
    "pts": "opp_pts_per100",
    "reb": "opp_reb_per100",
    "ast": "opp_ast_per100",
    "fg3m": "opp_fg3m_per100",
}


def _lookup_opponent_defense(
    df: pd.DataFrame,
    market: str,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Attach point-in-time opponent defense and pace to each row.

    Each row reads the latest snapshot of its opponent dated strictly before
    the row's own game_date (see utils/nba_defense.py), so training rows and
    the prediction row use the same rule and neither can see the game itself.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame with 'game_date' and 'opponent' (or 'matchup').
    market : str
        Stat market (pts, reb, ast, fg3m).
    as_of_date : str or None
        Optional extra cap: ignore snapshots dated on or after this date.
    """
    df = df.copy()
    def_col = _MARKET_DEF_COL.get(market, "def_rating")
    if "opponent" not in df.columns:
        df["opponent"] = df["matchup"].str.strip().str[-3:]
    return attach_point_in_time(
        df,
        {def_col: "opp_def_rating_normalized", "opp_pace": "opp_pace_normalized"},
        before=as_of_date,
    )


def _load_best_params(market: str) -> dict | None:
    """Load Optuna-tuned params if available."""
    params_path = MODEL_DIR / f"best_params_{market}.json"
    if params_path.exists():
        with open(params_path) as f:
            return json.load(f)
    return None


def _build_model(market: str) -> StackingRegressor:
    """Build a StackingRegressor ensemble for the given market."""
    params = _load_best_params(market) or {}
    default_depth = {"pts": 5, "reb": 4, "ast": 4, "fg3m": 3}.get(market, 4)
    depth = params.get("gbr_depth", default_depth)

    gbr = GradientBoostingRegressor(
        n_estimators=params.get("gbr_n", 400),
        learning_rate=params.get("gbr_lr", 0.04),
        max_depth=depth,
        subsample=params.get("gbr_sub", 0.8),
        min_samples_leaf=5,
        random_state=42,
    )
    rf = RandomForestRegressor(
        n_estimators=params.get("rf_n", 300),
        max_depth=params.get("rf_max_depth", depth + 2),
        min_samples_leaf=5,
        max_features=params.get("rf_max_features", 0.7),
        n_jobs=-1,
        random_state=42,
    )

    try:
        import xgboost as xgb

        xgb_model = xgb.XGBRegressor(
            n_estimators=params.get("xgb_n", 400),
            max_depth=params.get("xgb_depth", depth),
            learning_rate=params.get("xgb_lr", 0.04),
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        )
        estimators = [("gbr", gbr), ("rf", rf), ("xgb", xgb_model)]
    except ImportError:
        estimators = [("gbr", gbr), ("rf", rf)]

    try:
        import lightgbm as lgb

        lgb_model = lgb.LGBMRegressor(
            n_estimators=params.get("lgb_n", 400),
            max_depth=params.get("lgb_depth", depth),
            learning_rate=params.get("lgb_lr", 0.04),
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        estimators = [*estimators, ("lgb", lgb_model)]
    except (ImportError, OSError):
        # OSError can occur when LightGBM native library (libomp) is missing
        pass

    return StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=4,
        n_jobs=-1,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def load_training_logs(select_cols: str, market: str, cutoff_date: str | None) -> pd.DataFrame:
    """Game logs for training, strictly before *cutoff_date* when given."""
    sql = f"SELECT {select_cols} FROM nba_player_game_logs WHERE {market} IS NOT NULL"
    params: list[Any] = []
    if cutoff_date is not None:
        sql += " AND game_date < ?"
        params.append(cutoff_date)
    sql += " ORDER BY player_id, game_date"
    return read_dataframe(sql, params)


def train(market: str, cutoff_date: str | None = None) -> None:
    """Train the model for *market* and save it to disk.

    cutoff_date : str or None
        Train only on games strictly before this date (YYYY-MM-DD). A run for
        date D must pass D, or the model fits on D's own box scores.
    """
    if market not in VALID_MARKETS:
        raise ValueError(f"Unknown market '{market}'. Valid: {VALID_MARKETS}")

    model_path = MODEL_DIR / f"{market}_model.joblib"
    feature_cols = get_feature_cols(market)
    stats_needed = _MARKET_STATS[market]

    # Build the column list for the query (always include fga for usage features)
    base_cols = (
        "player_id, player_name, team_abbreviation, season, game_id, game_date, matchup, min, fga"
    )
    extra_cols = ", ".join(c for c in stats_needed if c not in {"min", "fga"})
    select_cols = f"{base_cols}, {extra_cols}" if extra_cols else base_cols

    log.info("[%s] Loading game logs for training (before %s) …", market, cutoff_date or "all")
    df = load_training_logs(select_cols, market, cutoff_date)

    if df.empty:
        log.error("[%s] No data found in nba_player_game_logs. Run ingest first.", market)
        return

    log.info("[%s] Engineering features on %d rows …", market, len(df))
    df = _engineer_features(df, market)

    trained_through = pd.to_datetime(df["game_date"]).max().strftime("%Y-%m-%d")

    # Point-in-time per row: each game reads only snapshots dated before it.
    df = _lookup_opponent_defense(df, market)

    df = df.dropna(subset=feature_cols + [market])

    # For pts/reb/ast: train on per-minute rate to enable minutes × rate decomposition.
    # Filter out rows where min < 5 to avoid noisy division.
    if market in {"pts", "reb", "ast"}:
        df = df[df["min"] >= 5].copy()
        df = df.copy()
        df["_rate_target"] = df[market] / df["min"]
        y_col = "_rate_target"
    else:
        y_col = market

    log.info("[%s] Training on %d rows after dropping NaN rows", market, len(df))

    X = df[feature_cols].values
    y = df[y_col].values

    # TimeSeriesSplit cross-validation for honest MAE tracking
    tscv = TimeSeriesSplit(n_splits=4)
    fold_maes = []
    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X)):
        fold_model = _build_model(market)
        fold_model.fit(X[train_idx], y[train_idx])
        fold_preds = fold_model.predict(X[val_idx])
        fold_mae = float(np.mean(np.abs(fold_preds - y[val_idx])))
        fold_maes.append(fold_mae)
        log.info("[%s] Fold %d MAE: %.3f", market, fold_idx + 1, fold_mae)
    log.info(
        "[%s] CV MAE: %.3f +/- %.3f", market, float(np.mean(fold_maes)), float(np.std(fold_maes))
    )

    # Final model on full dataset
    model = _build_model(market)
    model.fit(X, y)

    train_preds = model.predict(X)
    train_mae = float(np.mean(np.abs(train_preds - y)))
    log.info("[%s] Training MAE: %.3f (full training set)", market, train_mae)

    joblib.dump(model, model_path)
    write_model_meta(model_path, trained_through, cutoff_date)
    log.info("[%s] Model saved to %s (trained through %s)", market, model_path, trained_through)


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------


def _get_todays_games() -> list[dict[str, Any]]:
    """Return today's NBA games from nba_api live scoreboard."""
    try:
        from nba_api.live.nba.endpoints import scoreboard

        board = scoreboard.ScoreBoard()
        games_data = board.get_dict()["scoreboard"]["games"]
        games = []
        for g in games_data:
            games.append(
                {
                    "game_id": g["gameId"],
                    "game_date": g["gameEt"][:10],
                    "home_team": g["homeTeam"]["teamTricode"],
                    "away_team": g["awayTeam"]["teamTricode"],
                }
            )
        return games
    except Exception as exc:
        log.warning("Could not fetch live scoreboard: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def _load_minutes_predictions(
    game_date: str,
    slate_players: pd.DataFrame | None = None,
) -> dict[str, dict[str, float]]:
    """Return a {player_id: {predicted_minutes, minutes_sigma}} lookup for *game_date*.

    Uses the saved MinutesModel unless it was trained on games on or after
    *game_date*; then (or when none is saved) a model is trained in memory on
    games strictly before *game_date*. player_id keys are strings. Falls back
    to an empty dict if the model or data is unavailable.
    """
    import os

    try:
        from models.nba.minutes_model import MinutesModel
    except ImportError as exc:
        log.warning("[minutes] MinutesModel unavailable: %s", exc)
        return {}

    db_path = os.environ.get("SQLITE_DB_PATH", str(MODEL_DIR.parent.parent / "nfl_data.db"))
    minutes_model_path = MODEL_DIR / "minutes_model.joblib"
    mm = MinutesModel()
    loaded = False
    if minutes_model_path.exists() and not model_saw_target_date(minutes_model_path, game_date):
        try:
            mm.load(str(minutes_model_path))
            loaded = True
            log.info("[minutes] Loaded pre-trained minutes model from %s", minutes_model_path)
        except Exception as exc:
            log.warning("[minutes] Could not load saved minutes model (%s); training fresh.", exc)
    if not loaded:
        log.info("[minutes] Training MinutesModel on games before %s …", game_date)
        result = mm.train(db_path, cutoff_date=game_date)
        log.info(
            "[minutes] MinutesModel trained: cv_mae=%.3f n_samples=%d",
            result["cv_mae"],
            result["n_samples"],
        )
        if not minutes_model_path.exists() and mm.is_trained:
            try:
                mm.save(str(minutes_model_path))
            except Exception as exc:
                log.warning("[minutes] Could not save minutes model: %s", exc)

    players = None
    if slate_players is not None:
        players = slate_players.to_dict("records")
    try:
        predictions = mm.predict(db_path, target_date=game_date, players=players)
    except Exception as exc:
        log.warning("[minutes] MinutesModel.predict() failed: %s", exc)
        return {}

    return {
        p["player_id"]: {
            "predicted_minutes": p["predicted_minutes"],
            "minutes_sigma": p["minutes_sigma"],
        }
        for p in predictions
    }


def resolve_slate(game_date: str | None) -> tuple[str | None, list[dict[str, Any]]]:
    """Return (target_date, games) without reading the target date's box scores."""
    if game_date:
        return game_date, get_slate(game_date)
    games = _get_todays_games()
    if not games:
        return None, []
    return str(games[0]["game_date"])[:10], games


def build_slate_features(
    market: str,
    target_date: str,
    games: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature rows for every rostered slate player on *target_date*.

    Returns (target_rows, history). History holds only games strictly before
    *target_date*; each target row is a synthetic stat-less row appended to
    that history, so its rolling windows end with the player's latest game and
    its rest / home / opponent features describe the target game.
    """
    stats_needed = _MARKET_STATS[market]
    base_cols = (
        "player_id, player_name, team_abbreviation, season, game_id, game_date, matchup, min, fga"
    )
    extra_cols = ", ".join(c for c in stats_needed if c not in {"min", "fga"})
    select_cols = f"{base_cols}, {extra_cols}" if extra_cols else base_cols

    history = read_dataframe(
        f"SELECT {select_cols} FROM nba_player_game_logs "
        f"WHERE game_date < ? ORDER BY player_id, game_date",
        [target_date],
    )
    if history.empty:
        return pd.DataFrame(), history

    slate_players = load_slate_players(target_date, games)
    # The roster includes players a pregame report has already ruled out.
    out_ids = pregame_out_player_ids(target_date)
    if out_ids:
        slate_players = slate_players[~slate_players["player_id"].isin(out_ids)]
    game_counts = history.groupby("player_id").size()
    slate_players = slate_players[
        slate_players["player_id"].map(game_counts).fillna(0) >= MIN_GAMES_FOR_PREDICTION
    ]
    if slate_players.empty:
        return pd.DataFrame(), history

    combined = append_target_rows(history, slate_players, target_date)
    feats = _engineer_features(combined, market)
    feats = _lookup_opponent_defense(feats, market)
    target_rows = feats[feats["_is_target"].astype(bool)].copy().reset_index(drop=True)
    return target_rows, history


def predict(
    market: str,
    game_date: str | None = None,
    _minutes_lookup: dict | None = None,
) -> int:
    """Generate projections for *market* on *game_date* (today's scoreboard if None).

    Works before tipoff: the slate comes from the schedule and rosters, and
    every input is dated strictly before the target date. Refuses to run with a
    saved model that was trained on the target date or later.

    Parameters
    ----------
    market : str
        One of pts, reb, ast, fg3m.
    game_date : str or None
        Target date in YYYY-MM-DD format. Uses live scoreboard if None.
    _minutes_lookup : dict or None
        Pre-built {player_id: {predicted_minutes, minutes_sigma}} mapping.
        If None, the MinutesModel is loaded/trained automatically.
        Pass an existing dict when calling predict() for multiple markets to
        avoid reloading the MinutesModel on every call.

    Returns the number of projections written.
    """
    if market not in VALID_MARKETS:
        raise ValueError(f"Unknown market '{market}'. Valid: {VALID_MARKETS}")

    model_path = MODEL_DIR / f"{market}_model.joblib"
    if not model_path.exists():
        log.error(
            "[%s] Model not found at %s. Run --train --market %s first.",
            market,
            model_path,
            market,
        )
        return 0

    today, games = resolve_slate(game_date)
    if not games or today is None:
        log.info("[%s] No games for %s. Nothing to project.", market, game_date or "today")
        return 0

    saw_target = model_saw_target_date(model_path, today)
    if saw_target:
        log.error(
            "[%s] Saved model was trained on games on or after %s; its projections for that "
            "date would include the outcome. Retrain with --train --date %s.",
            market,
            today,
            today,
        )
        return 0
    if saw_target is None:
        log.warning(
            "[%s] Saved model has no training metadata; cannot verify it excludes %s.",
            market,
            today,
        )

    model = joblib.load(model_path)
    feature_cols = get_feature_cols(market)
    log.info("[%s] Generating projections for %s (%d games) …", market, today, len(games))

    players_today, df_all = build_slate_features(market, today, games)
    if df_all.empty:
        log.error("[%s] No historical game logs found. Run ingest first.", market)
        return 0
    if players_today.empty:
        log.info("[%s] No rostered players with enough history for %s's teams.", market, today)
        return 0

    log.info("[%s] Projecting %d players …", market, len(players_today))

    # Load minutes predictions once (caller may pass a pre-built lookup for multi-market runs)
    minutes_lookup = (
        _minutes_lookup
        if _minutes_lookup is not None
        else _load_minutes_predictions(
            today,
            players_today[
                ["player_id", "team_abbreviation", "opponent", "home_game", "game_id"]
            ].rename(columns={"team_abbreviation": "team"}),
        )
    )

    # Build team -> game context mapping
    team_game: dict[str, dict] = {}
    for g in games:
        team_game[g["home_team"]] = {**g, "home_game": 1}
        team_game[g["away_team"]] = {**g, "home_game": 0}

    X = players_today[feature_cols].fillna(0).values
    preds = model.predict(X)

    # Confidence: inverse of rolling std (capped [0.01, 0.99])
    rolling_std = df_all.groupby("player_id")[market].apply(
        lambda s: s.rolling(10, min_periods=3).std().iloc[-1] if len(s) >= 3 else np.nan
    )
    _scale = {"pts": 30.0, "reb": 15.0, "ast": 12.0, "fg3m": 6.0}
    scale = _scale.get(market, 20.0)
    players_today = players_today.copy()
    players_today["confidence"] = players_today["player_id"].map(
        lambda pid: max(0.01, min(0.99, 1 - (rolling_std.get(pid, scale * 0.2) / scale)))
    )

    # Pre-compute player history for sigma (Phase 1)
    player_history = df_all.groupby("player_id")[market].apply(list)

    is_rate_market = market in {"pts", "reb", "ast"}
    season_val = season_for_date(today)

    rows = []
    for (_, row), rate_or_count in zip(players_today.iterrows(), preds):
        g = team_game.get(row["team_abbreviation"], {})
        pid = int(row["player_id"])
        opponent = str(row.get("opponent", "UNK"))

        # Look up minutes prediction for this player (keyed as string)
        min_info = minutes_lookup.get(str(pid), {})
        pred_minutes = min_info.get("predicted_minutes", None)

        if is_rate_market:
            # Model predicts per-minute rate; multiply by predicted_minutes for final stat
            predicted_rate = float(rate_or_count)
            if pred_minutes is not None and pred_minutes > 0:
                adjusted_proj = float(predicted_rate * pred_minutes)
            else:
                # Fallback: use player's recent average minutes if no minutes prediction
                recent_min = float(row.get("min_last5_avg", 0.0) or 0.0)
                fallback_min = max(recent_min, 10.0)
                adjusted_proj = float(predicted_rate * fallback_min)
                pred_minutes = fallback_min
            stored_rate: float | None = float(round(predicted_rate, 6))
        else:
            # fg3m: direct count prediction — no rate conversion
            adjusted_proj = float(rate_or_count)
            stored_rate = None

        # Phase 1: Compute player-specific sigma from historical variance
        history = player_history.get(pid, [])
        sigma = compute_player_sigma(history, market=market)

        # volatility_score: coefficient of variation (sigma / projection)
        # clamped to [0.0, 2.0] to avoid extreme outliers on tiny projections
        volatility_score = float(round(min(2.0, sigma / max(adjusted_proj, 0.5)), 4))

        # usage_rate: player's recent minutes share (proxy for volume certainty)
        usage_rate = float(round(float(row.get("min_share", 0.0) or 0.0), 4))

        # Build a deterministic game_id to avoid "unknown" collisions.
        # Use the real game_id when available; otherwise synthesize one from
        # date + sorted team abbreviations so all players in the same game
        # share the same id and the UNIQUE(player_id, game_id, market)
        # constraint works correctly.
        raw_game_id = g.get("game_id")
        if raw_game_id:
            game_id_val = str(raw_game_id)
        else:
            home = g.get("home_team", row["team_abbreviation"])
            away = g.get("away_team", opponent)
            teams_key = "_".join(sorted([str(home), str(away)]))
            game_id_val = f"{today}_{teams_key}"

        # Phase 4: rate_sigma — uncertainty in per-minute rate for rate markets.
        # rate_sigma = sigma / predicted_minutes so MC can reconstruct the rate distribution.
        if is_rate_market and pred_minutes is not None and pred_minutes > 0:
            rate_sigma_val: float | None = float(round(sigma / pred_minutes, 6))
        else:
            rate_sigma_val = None

        rows.append(
            (
                pid,
                str(row["player_name"]),
                str(row["team_abbreviation"]),
                season_val,
                today,
                game_id_val,
                market,
                float(round(adjusted_proj, 2)),
                float(round(row["confidence"], 4)),
                float(round(sigma, 4)),
                volatility_score,
                usage_rate,
                float(round(pred_minutes, 4)) if pred_minutes is not None else None,
                float(round(stored_rate, 6)) if stored_rate is not None else None,
                rate_sigma_val,
            )
        )

    sql = """
        INSERT OR REPLACE INTO nba_projections (
            player_id, player_name, team, season, game_date,
            game_id, market, projected_value, confidence, sigma,
            volatility_score, usage_rate, predicted_minutes, predicted_rate,
            rate_sigma
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    executemany(sql, rows)
    log.info("[%s] Wrote %d projections to nba_projections for %s", market, len(rows), today)
    return len(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA multi-market stat projection model")
    parser.add_argument("--train", action="store_true", help="Train and save the model(s)")
    parser.add_argument("--predict", action="store_true", help="Generate projections")
    parser.add_argument(
        "--market",
        default="pts",
        help=f"Market to train/predict: one of {sorted(VALID_MARKETS)} or 'all' (default: pts)",
    )
    parser.add_argument(
        "--date",
        default=None,
        help=(
            "Slate date (YYYY-MM-DD). --predict projects this date; --train uses only games "
            "before it. Omitted: predict uses the live scoreboard, train uses every game."
        ),
    )
    args = parser.parse_args()

    if not args.train and not args.predict:
        parser.print_help()
        return

    markets: list[str]
    if args.market == "all":
        markets = sorted(VALID_MARKETS)
    elif args.market in VALID_MARKETS:
        markets = [args.market]
    else:
        parser.error(
            f"Unknown market '{args.market}'. Choose from {sorted(VALID_MARKETS)} or 'all'."
        )
        return

    for m in markets:
        if args.train:
            train(m, cutoff_date=args.date)
        if args.predict:
            predict(m, game_date=args.date)


if __name__ == "__main__":
    main()
