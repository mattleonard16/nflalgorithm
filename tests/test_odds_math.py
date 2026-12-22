"""Tests for American-odds conversions (utils/odds_math.py)."""

from __future__ import annotations

import pytest

import utils.odds_math
from utils.odds_math import implied_probability, implied_probability_no_vig


@pytest.mark.parametrize(
    ("odds", "expected"),
    [(-110, 110 / 210), (-200, 200 / 300), (100, 0.5), (150, 0.4)],
)
def test_implied_probability_converts_american_odds(odds: int, expected: float) -> None:
    assert implied_probability(odds) == pytest.approx(expected)


def test_no_vig_splits_a_symmetric_book_evenly() -> None:
    p_over, p_under = implied_probability_no_vig(-110, -110)
    assert p_over == pytest.approx(0.5)
    assert p_under == pytest.approx(0.5)


def test_no_vig_sums_to_one_and_keeps_the_favorite_ahead() -> None:
    p_over, p_under = implied_probability_no_vig(-130, 110)
    assert p_over + p_under == pytest.approx(1.0)
    assert p_over > p_under


def test_no_vig_removes_margin_from_the_raw_price() -> None:
    p_over, _ = implied_probability_no_vig(-110, -110)
    assert p_over < implied_probability(-110)


def test_implied_probability_no_vig_raises_on_zero_total(monkeypatch):
    """Guards against degenerate input — both raw probs sum to 0."""
    monkeypatch.setattr(utils.odds_math, "implied_probability", lambda _: 0.0)
    with pytest.raises(ValueError):
        implied_probability_no_vig(-110, -110)


@pytest.mark.parametrize("odds", [0, 50, -50, 99, -99, float("nan")])
def test_values_strictly_between_minus_and_plus_100_are_rejected(odds):
    """No American price lies in (-100, +100). Accepting 50 returned 0.667 and
    priced a bet off a bad cell."""
    with pytest.raises(ValueError, match="American odds"):
        implied_probability(odds)
    with pytest.raises(ValueError, match="American odds"):
        utils.odds_math.american_to_decimal(odds)
    with pytest.raises(ValueError, match="American odds"):
        implied_probability_no_vig(-110, odds)


@pytest.mark.parametrize("odds", [-100, 100])
def test_even_money_is_valid_at_both_signs(odds):
    assert implied_probability(odds) == pytest.approx(0.5)
    assert utils.odds_math.american_to_decimal(odds) == pytest.approx(2.0)
