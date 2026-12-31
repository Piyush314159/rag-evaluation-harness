import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.shared.chroma_store import (
    collection_identity,
    create_collection,
    open_store,
    write_manifest,
)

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


class B1StoreTests(unittest.TestCase):
    def test_resume_keeps_existing_passages_and_rejects_changed_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            client = open_store(root / "chroma")
            sources = ["datasets/fujitsu/documents.csv"]
            settings = {"dimensions": 2, "chunk_size": 224}
            identity = collection_identity(settings, sources)
            collection = create_collection(client, "b1_test", identity, "corpus")
            collection.upsert(ids=["17:0"], embeddings=[[1.0, 0.0]], documents=["Policy"])
            manifest = root / "manifest.json"
            write_manifest(manifest, {"collection": collection.name, "records": 1})

            saved = json.loads(manifest.read_text())
            resumed = create_collection(client, saved["collection"], identity, "corpus")
            self.assertEqual(resumed.count(), saved["records"])
            changed = collection_identity({**settings, "chunk_size": 128}, sources)
            with self.assertRaises(ValueError):
                create_collection(client, saved["collection"], changed, "corpus")
            self.assertEqual(resumed.get(ids=["17:0"])["documents"], ["Policy"])
