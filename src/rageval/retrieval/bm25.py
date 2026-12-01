"""Document-level Okapi BM25 using an in-memory inverted index."""

from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from heapq import nsmallest
from math import log1p
from typing import Iterable, Mapping

from ..tokenization import TOKEN


@dataclass
class Postings:
    documents: array = field(default_factory=lambda: array("I"))
    frequencies: array = field(default_factory=lambda: array("I"))


@dataclass(frozen=True)
class Hit:
    filename: str
    score: float


class BM25:
    def __init__(self, documents: Iterable[tuple[str, str]], k1: float = 1.2, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.filenames: list[str] = []
        self.postings: dict[str, Postings] = defaultdict(Postings)
        lengths = []
        for index, (filename, text) in enumerate(documents):
            tokens = TOKEN.findall(text.casefold())
            self.filenames.append(filename)
            lengths.append(len(tokens))
            for term, frequency in Counter(tokens).items():
                posting = self.postings[term]
                posting.documents.append(index)
                posting.frequencies.append(frequency)

        if not sum(lengths):
            raise ValueError("The corpus contains no indexable words.")
        if len(set(self.filenames)) != len(self.filenames):
            raise ValueError("Document filenames must be unique.")
        average_length = sum(lengths) / len(lengths)
        self.length_penalties = [k1 * (1 - b + b * length / average_length) for length in lengths]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return matching documents ordered by score, breaking ties by filename."""
        if k < 1:
            raise ValueError("k must be positive")
        scores = self._scores(query)
        best = nsmallest(k, scores, key=lambda index: (-scores[index], self.filenames[index]))
        return [Hit(self.filenames[index], scores[index]) for index in best]

    def search_grouped(self, query: str, groups: Mapping[str, str], k: int = 5) -> list[Hit]:
        """Rank source files by their best matching passage score."""
        return [Hit(source, hit.score) for source, hit in self._rank_groups(query, groups, k)]

    def search_grouped_passages(self, query: str, groups: Mapping[str, str], k: int = 5) -> list[Hit]:
        """Return the winning passage ID from each of the top source files."""
        return [hit for _, hit in self._rank_groups(query, groups, k)]

    def _rank_groups(self, query: str, groups: Mapping[str, str], k: int) -> list[tuple[str, Hit]]:
        if k < 1:
            raise ValueError("k must be positive")
        best_by_group: dict[str, Hit] = {}
        for index, score in self._scores(query).items():
            passage = self.filenames[index]
            group = groups[passage]
            previous = best_by_group.get(group)
            if previous is None or (-score, passage) < (-previous.score, previous.filename):
                best_by_group[group] = Hit(passage, score)
        return nsmallest(k, best_by_group.items(), key=lambda pair: (-pair[1].score, pair[0]))

    def _scores(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(TOKEN.findall(query.casefold())):
            posting = self.postings.get(term)
            if posting is None:
                continue
            df = len(posting.documents)
            idf = log1p((len(self.filenames) - df + 0.5) / (df + 0.5))
            weight = idf * (self.k1 + 1)
            for index, tf in zip(posting.documents, posting.frequencies):
                scores[index] += weight * tf / (tf + self.length_penalties[index])
        return scores
