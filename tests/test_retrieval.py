import unittest

from agent.shared.bm25 import BM25
from agent.shared.fusion import reciprocal_rank_fusion


class RetrievalTests(unittest.TestCase):
    def test_bm25_ranks_matches_and_breaks_ties_by_filename(self):
        index = BM25([
            ("z.txt", "driver update"),
            ("a.txt", "driver update"),
            ("strong.txt", "driver driver"),
            ("unrelated.txt", "old release"),
        ])

        hits = index.search("DRIVER")

        self.assertEqual(
            [hit.filename for hit in hits], ["strong.txt", "a.txt", "z.txt"]
        )

    def test_fusion_rewards_overlap_and_breaks_ties_by_filename(self):
        ranking = reciprocal_rank_fusion(
            ["z.txt", "shared.txt"],
            ["a.txt", "shared.txt"],
        )

        self.assertEqual(ranking, ["shared.txt", "a.txt", "z.txt"])
