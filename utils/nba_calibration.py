"""NBA probability calibration using isotonic regression.

Market-specific calibrators (pts/reb/ast/fg3m) trained from historical
nba_bet_outcomes. Falls back to identity calibration when insufficient data.

The calibrator maps the value engine's raw win probability to a calibrated
one, so it is fit on that same raw probability: ``nba_bet_outcomes.p_win``,
recorded at grading from the materialized view (pre-calibration). Outcomes
graded before that column existed have no probability and are skipped; they
are not reconstructed from edge. Pushes are excluded (neither win nor loss).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from utils.db import read_dataframe

if TYPE_CHECKING:
    from sklearn.isotonic import IsotonicRegression


_DEFAULT_MIN_SAMPLES = 50
_MARKETS = ["pts", "reb", "ast", "fg3m"]


def _compute_p_win_from_row(row: pd.Series) -> float | None:
    """The stored pre-calibration p_win for an outcome row, or None if absent."""
    p = row.get("p_win")
    if p is None or (isinstance(p, float) and pd.isna(p)):
        return None
    p = float(p)
    if not 0.0 <= p <= 1.0:
        return None
    return p


def load_calibration_outcomes(
    market: str | None = None,
    before_date: str | None = None,
    from_date: str | None = None,
) -> pd.DataFrame:
    """Settled win/loss outcomes with a stored p_win.

    Columns: game_date, market, p_win, y (1 win, 0 loss). *before_date* keeps
    games strictly before it; *from_date* keeps games on or after it.
    """
    sql = (
        "SELECT game_date, market, p_win, result FROM nba_bet_outcomes "
        "WHERE p_win IS NOT NULL AND LOWER(result) IN ('win', 'loss')"
    )
    params: list = []
    if market is not None:
        sql += " AND market = ?"
        params.append(market)
    if before_date is not None:
        sql += " AND game_date < ?"
        params.append(before_date)
    if from_date is not None:
        sql += " AND game_date >= ?"
        params.append(from_date)
    df = read_dataframe(sql, params)
    if df.empty:
        return pd.DataFrame(columns=["game_date", "market", "p_win", "y"])
    df = df.copy()
    df["p_win"] = pd.to_numeric(df["p_win"], errors="coerce")
    df = df[df["p_win"].between(0.0, 1.0)]
    df["y"] = (df["result"].str.lower() == "win").astype(int)
    return df[["game_date", "market", "p_win", "y"]].reset_index(drop=True)


def holdout_cutoff(game_dates: pd.Series, holdout_frac: float = 0.2) -> str | None:
    """First date of the most recent ~*holdout_frac* of distinct game dates.

    Fit on games before it, score on games from it on. None when there are
    fewer than two distinct dates to split.
    """
    dates = sorted(set(str(d)[:10] for d in game_dates))
    if len(dates) < 2:
        return None
    idx = min(len(dates) - 1, max(1, int(round(len(dates) * (1.0 - holdout_frac)))))
    return dates[idx]


class NBACalibrator:
    """Market-specific probability calibration using isotonic regression."""

    def __init__(self) -> None:
        self._calibrators: dict[str, IsotonicRegression] = {}
        self._sample_counts: dict[str, int] = {}

    def fit(
        self,
        min_samples: int = _DEFAULT_MIN_SAMPLES,
        before_date: str | None = None,
    ) -> dict[str, int]:
        """Train calibrators from nba_bet_outcomes.

        For each market, fit IsotonicRegression on (stored p_win, win=1/loss=0)
        when there are at least *min_samples* settled outcomes. *before_date*
        restricts training to games strictly before it, for time holdouts.

        Returns {market: n_samples} for markets with sufficient data.
        """
        from sklearn.isotonic import IsotonicRegression

        sample_counts: dict[str, int] = {}
        calibrators: dict[str, IsotonicRegression] = {}

        outcomes = load_calibration_outcomes(before_date=before_date)
        for market in _MARKETS:
            market_df = outcomes[outcomes["market"] == market]
            n = len(market_df)
            if n < min_samples:
                continue
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(market_df[["p_win"]].to_numpy(), market_df["y"].to_numpy())
            calibrators[market] = iso
            sample_counts[market] = n

        self._calibrators = calibrators
        self._sample_counts = sample_counts
        return dict(sample_counts)

    def brier_score(
        self,
        market: str,
        from_date: str | None = None,
        before_date: str | None = None,
        calibrated: bool = True,
    ) -> tuple[float | None, int]:
        """Brier score (mean squared error) on outcomes in a date window.

        Returns (score, n). Score is None when the window has no outcomes.
        """
        df = load_calibration_outcomes(market, before_date=before_date, from_date=from_date)
        if df.empty:
            return None, 0
        p = df["p_win"].tolist()
        if calibrated:
            p = [self.calibrate(x, market) for x in p]
        score = sum((pi - yi) ** 2 for pi, yi in zip(p, df["y"].tolist(), strict=True)) / len(df)
        return round(score, 6), len(df)

    def calibrate(self, p_raw: float, market: str) -> float:
        """Apply calibration. Falls back to identity if no calibrator for market."""
        if market not in self._calibrators:
            return p_raw
        calibrated = float(self._calibrators[market].predict([[p_raw]])[0])
        return max(0.0, min(1.0, calibrated))

    def save(self, path: str) -> None:
        """Save calibrators to joblib file."""
        import joblib

        joblib.dump(
            {
                "calibrators": self._calibrators,
                "sample_counts": self._sample_counts,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load calibrators from joblib file."""
        import joblib

        data = joblib.load(path)
        self._calibrators = data["calibrators"]
        self._sample_counts = data["sample_counts"]

    def reliability_data(self, market: str, n_bins: int = 10) -> pd.DataFrame:
        """Return binned calibration data for reliability diagrams.

        Returns DataFrame with columns: bin_center, predicted_prob, observed_freq, count.
        Requires that the calibrator was fit with raw training data available;
        this method rebuilds from nba_bet_outcomes for the given market.
        """
        outcomes = load_calibration_outcomes(market)
        if outcomes.empty:
            return pd.DataFrame(
                columns=["bin_center", "predicted_prob", "observed_freq", "count"]
            )

        p_raw_valid = outcomes["p_win"].tolist()
        y_arr = outcomes["y"].tolist()

        # Apply calibration if available
        if market in self._calibrators:
            p_cal = [self.calibrate(p, market) for p in p_raw_valid]
        else:
            p_cal = p_raw_valid

        bin_edges = [i / n_bins for i in range(n_bins + 1)]
        rows = []
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            bin_center = (lo + hi) / 2.0
            indices = [j for j, p in enumerate(p_cal) if lo <= p < hi]
            # Include upper edge in last bin
            if i == n_bins - 1:
                indices = [j for j, p in enumerate(p_cal) if lo <= p <= hi]
            count = len(indices)
            if count == 0:
                observed_freq = float("nan")
                predicted_prob = float("nan")
            else:
                observed_freq = sum(y_arr[j] for j in indices) / count
                predicted_prob = sum(p_cal[j] for j in indices) / count
            rows.append(
                {
                    "bin_center": bin_center,
                    "predicted_prob": predicted_prob,
                    "observed_freq": observed_freq,
                    "count": count,
                }
            )

        return pd.DataFrame(rows)
