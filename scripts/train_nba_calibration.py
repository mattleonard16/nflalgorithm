"""Train NBA probability calibration model from historical outcomes.

Reads from nba_bet_outcomes table, fits market-specific isotonic regression
calibrators, and saves the model to models/nba/calibration.joblib.

Usage:
    DB_BACKEND=sqlite SQLITE_DB_PATH=nfl_data.db uv run python scripts/train_nba_calibration.py
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.db import executemany
from utils.nba_calibration import NBACalibrator, holdout_cutoff, load_calibration_outcomes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent.parent / "models" / "nba"
OUTPUT_PATH = MODEL_DIR / "calibration.joblib"
MIN_SAMPLES = 50


HOLDOUT_FRAC = 0.2


def _holdout_brier(market: str, cutoff: str | None) -> dict:
    """Out-of-time Brier for *market*: fit before *cutoff*, score from it on.

    Returns {"raw", "calibrated", "n"}; scores are None when there is no
    holdout window or the earlier window is too small to fit a calibrator.
    """
    empty = {"raw": None, "calibrated": None, "n": 0}
    if cutoff is None:
        return empty
    early = NBACalibrator()
    counts = early.fit(min_samples=MIN_SAMPLES, before_date=cutoff)
    if market not in counts:
        return empty
    raw, n = early.brier_score(market, from_date=cutoff, calibrated=False)
    calibrated, _ = early.brier_score(market, from_date=cutoff, calibrated=True)
    return {"raw": raw, "calibrated": calibrated, "n": n}


def _save_training_metadata(
    trained_at: str,
    market: str,
    n_samples: int,
    brier_score: float | None,
) -> None:
    """Write calibration training run to nba_calibration_history."""
    executemany(
        "INSERT OR REPLACE INTO nba_calibration_history "
        "(trained_at, market, n_samples, brier_score) "
        "VALUES (?, ?, ?, ?)",
        [(trained_at, market, n_samples, brier_score)],
    )


def main() -> None:
    logger.info("Training NBA probability calibration model...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    calibrator = NBACalibrator()
    sample_counts = calibrator.fit(min_samples=MIN_SAMPLES)

    if not sample_counts:
        logger.warning(
            "No markets have sufficient data (>= %d samples). "
            "Model will use identity calibration. "
            "Run outcome recording first to accumulate data.",
            MIN_SAMPLES,
        )
    else:
        logger.info("Calibrated markets: %s", list(sample_counts.keys()))

    trained_at = datetime.now(timezone.utc).isoformat()

    # The saved calibrator is fit on every outcome; its quality is measured on
    # the latest dates by a second calibrator fit only on earlier ones.
    cutoff = holdout_cutoff(load_calibration_outcomes()["game_date"], HOLDOUT_FRAC)
    logger.info("Holdout: outcomes on or after %s", cutoff or "N/A (fewer than 2 dates)")

    for market, n_samples in sample_counts.items():
        holdout = _holdout_brier(market, cutoff)
        fmt = lambda v: f"{v:.4f}" if v is not None else "N/A"  # noqa: E731
        logger.info(
            "  %s: n_samples=%d  holdout n=%d brier raw=%s calibrated=%s",
            market,
            n_samples,
            holdout["n"],
            fmt(holdout["raw"]),
            fmt(holdout["calibrated"]),
        )
        _save_training_metadata(trained_at, market, n_samples, holdout["calibrated"])

    calibrator.save(str(OUTPUT_PATH))
    logger.info("Calibration model saved to %s", OUTPUT_PATH)

    # Report markets that were skipped
    all_markets = {"pts", "reb", "ast", "fg3m"}
    skipped = all_markets - set(sample_counts.keys())
    if skipped:
        logger.info(
            "Skipped markets (< %d samples): %s — using identity calibration",
            MIN_SAMPLES,
            sorted(skipped),
        )


if __name__ == "__main__":
    main()
