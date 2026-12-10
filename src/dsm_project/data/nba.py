"""Build cutoff-safe NBA team snapshots from completed regular-season games."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TeamGame:
    """One completed regular-season game from a single team's perspective."""

    game_id: str
    game_number: int
    points_for: int
    points_against: int


@dataclass(frozen=True)
class TeamSnapshot:
    """Features and simple baseline immediately after the cutoff game."""

    cutoff_game_id: str
    games_played: int
    wins: int
    losses: int
    mean_scoring_margin: float
    projected_wins: float


def build_team_snapshot(
    games: Sequence[TeamGame], *, cutoff: int = 20, scheduled_games: int = 82
) -> TeamSnapshot:
    """Summarize one team's season through a complete, eligible game prefix.

    Callers supply one team's games for one season. Game numbers count eligible
    completed games only. Rows after the cutoff do not affect the snapshot.
    """
    if not 1 <= cutoff <= scheduled_games:
        raise ValueError("Cutoff must be within the scheduled regular season")
    prefix = sorted(
        (game for game in games if game.game_number <= cutoff),
        key=lambda game: game.game_number,
    )
    if [game.game_number for game in prefix] != list(range(1, cutoff + 1)):
        raise ValueError("Snapshot requires each game through the cutoff exactly once")
    if len({game.game_id for game in prefix}) != cutoff:
        raise ValueError("Snapshot contains duplicate game IDs")
    if any(
        not game.game_id
        or min(game.points_for, game.points_against) < 0
        or game.points_for == game.points_against
        for game in prefix
    ):
        raise ValueError("Snapshot requires game IDs and valid final scores")

    margins = [game.points_for - game.points_against for game in prefix]
    wins = sum(margin > 0 for margin in margins)
    return TeamSnapshot(
        cutoff_game_id=prefix[-1].game_id,
        games_played=cutoff,
        wins=wins,
        losses=cutoff - wins,
        mean_scoring_margin=sum(margins) / cutoff,
        projected_wins=wins / cutoff * scheduled_games,
    )
