import pytest

from dsm_project.data.nba_tiers import FinalTeamRecord, assign_conference_tiers


def conference_records() -> list[FinalTeamRecord]:
    return [
        FinalTeamRecord(str(rank), 61 - rank, 21 + rank, 9000, 9000)
        for rank in range(1, 16)
    ]


def test_conference_tier_boundaries():
    tiers = assign_conference_tiers(conference_records())
    assert [tiers[str(rank)] for rank in range(1, 16)] == (
        ["top"] * 5 + ["middle"] * 5 + ["bottom"] * 5
    )


@pytest.mark.parametrize(
    ("boundary", "higher", "lower"), [(5, "top", "middle"), (10, "middle", "bottom")]
)
def test_scoring_margin_breaks_equal_win_percentages(boundary, higher, lower):
    records = conference_records()
    wins = records[boundary - 1].wins
    records[boundary] = FinalTeamRecord(str(boundary + 1), wins, 82 - wins, 9001, 9000)
    tiers = assign_conference_tiers(records)
    assert tiers[str(boundary + 1)] == higher
    assert tiers[str(boundary)] == lower


@pytest.mark.parametrize("boundary", [5, 10])
def test_exact_tie_at_boundary_requires_review(boundary):
    records = conference_records()
    wins = records[boundary - 1].wins
    records[boundary] = FinalTeamRecord(str(boundary + 1), wins, 82 - wins, 9000, 9000)
    with pytest.raises(ValueError, match=f"boundary at rank {boundary}"):
        assign_conference_tiers(records)


def test_exact_tie_within_tier_preserves_membership():
    records = conference_records()
    records[1] = FinalTeamRecord("2", 60, 22, 9000, 9000)
    tiers = assign_conference_tiers(records)
    assert tiers["1"] == tiers["2"] == "top"
