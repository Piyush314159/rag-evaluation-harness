"""Combine rankings from retrievers with different scoring scales."""

from collections import defaultdict
from fractions import Fraction
from typing import Sequence


def reciprocal_rank_fusion(*rankings: Sequence[str], rank_constant: int = 60) -> list[str]:
    """Return unique filenames ordered by equal-weight RRF and then by filename."""
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative")

    scores: dict[str, Fraction] = defaultdict(Fraction)
    for ranking in rankings:
        for rank, filename in enumerate(dict.fromkeys(ranking), start=1):
            scores[filename] += Fraction(1, rank_constant + rank)
    return sorted(scores, key=lambda filename: (-scores[filename], filename))
