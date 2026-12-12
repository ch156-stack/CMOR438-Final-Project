"""Assign NBA conference tiers from final regular-season records."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from typing import Literal

ConferenceTier = Literal["top", "middle", "bottom"]
_TIERS: tuple[ConferenceTier, ...] = ("top", "middle", "bottom")


@dataclass(frozen=True)
class FinalTeamRecord:
    team_id: str
    wins: int
    losses: int
    points_for: int
    points_against: int

    def ranking_key(self) -> tuple[Fraction, Fraction]:
        games = self.wins + self.losses
        if (
            games <= 0
            or min(self.wins, self.losses, self.points_for, self.points_against) < 0
        ):
            raise ValueError(f"{self.team_id} has an invalid final record")
        return Fraction(self.wins, games), Fraction(
            self.points_for - self.points_against, games
        )


def assign_conference_tiers(
    records: Sequence[FinalTeamRecord],
) -> dict[str, ConferenceTier]:
    """Assign tiers for one complete conference in one season."""
    rankings = {record.team_id: record.ranking_key() for record in records}
    if len(rankings) != len(records):
        raise ValueError("Expected 15 distinct teams in one conference")
    assigned, boundaries = rank_conference_tiers(rankings)
    if boundaries:
        raise ValueError(
            f"Exact tie across conference tier boundary at rank {boundaries[0]}"
        )
    return assigned


def rank_conference_tiers(
    rankings: dict[str, tuple[Fraction, Fraction]],
) -> tuple[dict[str, ConferenceTier], list[int]]:
    """Assign unambiguous tiers and report boundaries crossed by tied teams."""
    if len(rankings) != 15:
        raise ValueError("Expected 15 distinct teams in one conference")
    ordered = sorted(rankings, key=rankings.__getitem__, reverse=True)
    assigned: dict[str, ConferenceTier] = {}
    boundaries = []
    start = 0
    for _, tied in groupby(ordered, key=rankings.__getitem__):
        teams = list(tied)
        end = start + len(teams)
        if start // 5 == (end - 1) // 5:
            assigned.update(dict.fromkeys(teams, _TIERS[start // 5]))
        else:
            boundaries.extend(rank for rank in (5, 10) if start < rank < end)
        start = end
    return assigned, boundaries
