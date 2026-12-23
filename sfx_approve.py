"""sfx-pack-af: the approval decision, as a pure function.

Standard library only and free of side effects, so serve.py and the tests use
the same code.

A candidate is approved when all three hold:
  1. it has been rated at least MIN_RATINGS times (a pair appearance is a rating),
  2. its mean "would I want to hear this twenty times a day" score is >= MIN_SCORE,
  3. it won at least MIN_WIN_RATE of the pairs it appeared in.

Export is refused until every candidate clears (1), so a sound cannot be
approved while others have barely been heard.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

MIN_RATINGS: int = 3
MIN_SCORE: float = 4.0
MIN_WIN_RATE: float = 0.6


@dataclass(frozen=True)
class SlugTally:
    """Everything known about one candidate, derived only from the records."""

    slug: str
    category: str
    ratings: int = 0
    wins: int = 0
    scores: tuple[int, ...] = field(default_factory=tuple)

    @property
    def mean_score(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.ratings if self.ratings else 0.0

    @property
    def approved(self) -> bool:
        return (
            self.ratings >= MIN_RATINGS
            and self.mean_score >= MIN_SCORE
            and self.win_rate >= MIN_WIN_RATE
        )

    def as_dict(self) -> dict:
        return {
            "slug": self.slug,
            "category": self.category,
            "ratings": self.ratings,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 3),
            "mean_score": round(self.mean_score, 2),
            "scores": list(self.scores),
            "approved": self.approved,
        }


@dataclass(frozen=True)
class Verdict:
    ready: bool
    reason: str
    approved: tuple[str, ...]
    tallies: tuple[SlugTally, ...]

    def as_dict(self) -> dict:
        return {
            "ready": self.ready,
            "reason": self.reason,
            "approved": list(self.approved),
            "tallies": [t.as_dict() for t in self.tallies],
            "thresholds": {
                "min_ratings": MIN_RATINGS,
                "min_score": MIN_SCORE,
                "min_win_rate": MIN_WIN_RATE,
            },
        }


def tally(
    candidates: Sequence[Mapping[str, str]],
    records: Iterable[Mapping[str, object]],
) -> tuple[SlugTally, ...]:
    """Fold rating records onto the candidate list.

    `candidates` is the manifest's rows (slug + category); every one of them
    appears in the output even with zero records, which is what keeps an unheard
    candidate visible instead of silently absent.
    """
    order = [c["slug"] for c in candidates]
    cats = {c["slug"]: c["category"] for c in candidates}
    ratings = {s: 0 for s in order}
    wins = {s: 0 for s in order}
    scores: dict[str, list[int]] = {s: [] for s in order}

    for rec in records:
        a = rec.get("a_slug")
        b = rec.get("b_slug")
        winner = rec.get("winner_slug")
        if not (isinstance(a, str) and a in ratings and isinstance(b, str) and b in ratings):
            raise ValueError(f"rating references an unknown slug: a={a!r} b={b!r}")
        if winner not in (a, b):
            raise ValueError(f"winner {winner!r} is neither side of the pair {a!r} / {b!r}")
        for slug, key in ((a, "score_a"), (b, "score_b")):
            raw = rec.get(key)
            if not isinstance(raw, int) or not 1 <= raw <= 5:
                raise ValueError(f"{key} for {slug!r} must be an int 1 to 5, got {raw!r}")
            ratings[slug] += 1
            scores[slug].append(raw)
        wins[str(winner)] += 1

    return tuple(
        SlugTally(slug=s, category=str(cats[s]), ratings=ratings[s], wins=wins[s], scores=tuple(scores[s]))
        for s in order
    )


def approve(
    candidates: Sequence[Mapping[str, str]],
    records: Iterable[Mapping[str, object]],
) -> Verdict:
    """Decide whether the pack can be exported, and which slugs make it."""
    tallies = tally(candidates, records)
    under = [t.slug for t in tallies if t.ratings < MIN_RATINGS]
    if under:
        return Verdict(
            ready=False,
            reason=(
                f"{len(under)} of {len(tallies)} candidates have fewer than "
                f"{MIN_RATINGS} ratings: {', '.join(under[:6])}"
                + (" ..." if len(under) > 6 else "")
            ),
            approved=(),
            tallies=tallies,
        )
    picked = tuple(t.slug for t in tallies if t.approved)
    return Verdict(
        ready=True,
        reason=f"{len(picked)} of {len(tallies)} candidates cleared the thresholds",
        approved=picked,
        tallies=tallies,
    )
