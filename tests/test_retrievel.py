import unittest

import numpy as np

from rageval.retrieval.bm25 import BM25
from rageval.retrieval.dense import rank_document_rows
from rageval.retrieval.fusion import reciprocal_rank_fusion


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

    def test_dense_ranking_preserves_index_order_for_equal_scores(self):
        queries = np.array([[1.0, 0.0], [0.0, 1.0]])
        documents = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])

        orders = [order.tolist() for order in rank_document_rows(queries, documents)]

        self.assertEqual(orders, [[0, 2, 1], [1, 0, 2]])

    def test_dense_ranking_rejects_non_finite_queries(self):
        queries = np.array([[np.nan, 0.0]])
        documents = np.array([[1.0, 0.0]])

        with self.assertRaisesRegex(ValueError, "Non-finite query embeddings"):
            list(rank_document_rows(queries, documents))