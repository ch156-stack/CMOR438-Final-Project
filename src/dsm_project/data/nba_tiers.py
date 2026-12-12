"""Assign NBA conference tiers from final regular-season records."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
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
    if len(records) != 15 or len({record.team_id for record in records}) != 15:
        raise ValueError("Expected 15 distinct teams in one conference")

    ranked = sorted(
        ((record.ranking_key(), record.team_id) for record in records),
        key=lambda entry: entry[0],
        reverse=True,
    )
    for boundary in (5, 10):
        if ranked[boundary - 1][0] == ranked[boundary][0]:
            raise ValueError(
                f"Exact tie across conference tier boundary at rank {boundary}"
            )

    return {team_id: _TIERS[index // 5] for index, (_, team_id) in enumerate(ranked)}
