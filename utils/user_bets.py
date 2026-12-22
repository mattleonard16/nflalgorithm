"""Settle the bets users recorded on their own slips.

Uses the card's grading rules, so a slip and the card agree on the same prop.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import pandas as pd

from utils.grading import calculate_profit_units, grade_bet
from utils.nfl_markets import MARKET_TO_STAT


def grade_user_bets(
    bets: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    final_teams: Collection[str],
    known_ids: Collection[str],
) -> list[dict[str, Any]]:
    """Grade every bet whose player's game is final, and skip the rest.

    ``actuals`` holds the week's stat rows keyed by the ids bets are stored
    under. A player with no stat row only pushes when his id is known and his
    club's game is final: he did not play. Any other missing row stays pending,
    because a push books zero profit as if the bet had settled.
    """
    settled = []
    stats_by_player = (
        {str(row["player_id"]): row for row in actuals.to_dict("records")}
        if not actuals.empty
        else {}
    )
    for bet in bets.to_dict("records"):
        stat_column = MARKET_TO_STAT.get(bet["market"])
        if stat_column is None:
            continue
        player_id = str(bet["player_id"])
        stats = stats_by_player.get(player_id)
        # Player ids start with the club: "KC_travis_kelce".
        team = str(stats["team"]) if stats else player_id.split("_", 1)[0]
        if team not in final_teams or (stats is None and player_id not in known_ids):
            continue

        actual = stats.get(stat_column) if stats else None
        actual = None if actual is None or pd.isna(actual) else float(actual)
        outcome = "push" if actual is None else grade_bet(actual, bet["line"], bet["side"])
        per_unit = calculate_profit_units(outcome, int(bet["price"]))
        dollars = bet.get("stake_dollars")
        settled.append(
            {
                "id": bet["id"],
                "actual_result": actual,
                "outcome": outcome,
                "profit_units": per_unit * float(bet["stake_units"]),
                "profit_dollars": (
                    None if dollars is None or pd.isna(dollars) else per_unit * float(dollars)
                ),
            }
        )
    return settled


__all__ = ["grade_user_bets"]
