from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from rageval.ingestion.corpus import fingerprint_corpus
from rageval.ingestion.indexing import QWEN_MODEL


@unittest.skipUnless(find_spec("chromadb"), "optional ChromaDB dependency is unavailable")
class ChromaIngestionTests(unittest.TestCase):
    def test_direct_build_resumes_and_serves_distinct_sources(self):
        from rageval.ingestion.chroma_store import PASSAGE_MANIFESTS
        from rageval.ingestion.indexing import build_chroma_passages, build_passage_bm25
        from rageval.retrieval.chroma import ChromaIndex

        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            store = root / "chroma"
            corpus.mkdir()
            (corpus / "controller.txt").write_text("  Read PV:STATUS for controller state.\n" * 40)
            (corpus / "network.txt").write_text("Check the Ethernet switch.")
            model = Mock()
            model.encode.side_effect = [np.array([[1, 0]]), RuntimeError("interrupted")]
            configuration = {"model": QWEN_MODEL, "dimensions": 2}
            args = (model, "qwen", configuration, corpus, store, 1)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                build_chroma_passages(*args)
            self.assertFalse((store / PASSAGE_MANIFESTS["qwen"]).exists())

            model.reset_mock()
            model.encode.side_effect = lambda texts, **options: np.tile([1, 0], (len(texts), 1))
            index = ChromaIndex(build_chroma_passages(*args))
            self.assertEqual(model.encode.call_count, index.count - 1)
            hits = index.search([1, 0], k=2)
            self.assertEqual({hit.filename for hit in hits}, {"controller.txt", "network.txt"})
            bm25, groups = build_passage_bm25(index.passages())
            ranked = bm25.search_grouped_passages("PV:STATUS", groups)
            [passage] = index.get([hit.filename for hit in ranked])
            self.assertIn("PV:STATUS", passage.text)
            self.assertEqual(passage.filename, "controller.txt")
            self.assertEqual(list(root.glob("**/*.npz")), [])

    def test_import_preserves_sources_and_only_publishes_matching_snapshots(self):
        from chromadb import PersistentClient
        from chromadb.config import Settings

        from rageval.ingestion.chroma_store import publish_qwen_chroma

        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            paths = [corpus / section / "doc.txt" for section in ("a", "b")]
            for path in paths:
                path.parent.mkdir(parents=True)
                path.write_text(path.parent.name)

            fingerprint, _ = fingerprint_corpus(paths)
            index = root / "index.npz"
            np.savez(
                index,
                filenames=[path.name for path in paths],
                vectors=np.eye(2, dtype=np.float32),
                configuration=json.dumps({
                    "model": QWEN_MODEL, "unit": "whole document", "dimensions": 2,
                    "corpus_sha256": fingerprint,
                }),
            )

            store = root / "chroma"
            manifest = publish_qwen_chroma(index, corpus, store)
            original = json.loads(manifest.read_text())
            client = PersistentClient(path=str(store), settings=Settings(anonymized_telemetry=False))
            collection = client.get_collection(original["collection"], embedding_function=None)
            result = collection.query(query_embeddings=[[0.0, 1.0]], n_results=1)
            self.assertEqual(result["ids"], [["b/doc.txt"]])
            self.assertEqual(result["metadatas"], [[{"source": "b/doc.txt", "filename": "doc.txt"}]])

            self.assertEqual(publish_qwen_chroma(index, corpus, store), manifest)
            self.assertEqual(collection.count(), 2)
            paths[1].parent.rename(corpus / "c")
            publish_qwen_chroma(index, corpus, store)
            moved = json.loads(manifest.read_text())
            self.assertNotEqual(moved["collection"], original["collection"])

            (corpus / "c" / "doc.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "does not match this corpus"):
                publish_qwen_chroma(index, corpus, store)
            self.assertEqual(json.loads(manifest.read_text()), moved)
