import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rageval.ingestion.corpus import document_paths, read_documents
from rageval.ingestion.passages import document_passages


class CorpusTests(unittest.TestCase):
    def test_paths_follow_index_order_and_skip_metadata(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / "nested"
            nested.mkdir()
            (nested / "a.txt").touch()
            (root / "z.txt").touch()
            (root / "._z.txt").touch()
            (root / "ignored.md").touch()
            (root / "directory.txt").mkdir()
            self.assertEqual(document_paths(root), [nested / "a.txt", root / "z.txt"])

    def test_fingerprint_uses_original_bytes(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.txt"
            raw = b"first\r\nsecond\xff"
            path.write_bytes(raw)
            digest = hashlib.sha256()
            self.assertEqual(
                list(read_documents([path], digest=digest)),
                [("source.txt", "first\r\nsecond\ufffd")],
            )
            expected = hashlib.sha256(b"source.txt\x00" + hashlib.sha256(raw).digest())
            self.assertEqual(digest.hexdigest(), expected.hexdigest())


class PassageTests(unittest.TestCase):
    def test_passages_keep_overlap_and_tail(self):
        words = [f"word{i}" for i in range(257)]
        first, second = list(document_passages(" ".join(words).upper()))
        self.assertEqual(first.split(), words[:256])
        self.assertEqual(second.split(), words[192:])

    def test_exact_window_and_tokenless_document_have_one_passage(self):
        self.assertEqual(list(document_passages("word " * 256)), [" ".join(["word"] * 256)])
        self.assertEqual(list(document_passages("...")), [""])
