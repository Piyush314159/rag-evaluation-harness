from contextlib import redirect_stdout
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rageval.ingestion.cleaning import clean_document
from rageval.ingestion.corpus import document_paths, fingerprint_corpus, read_documents
from rageval.ingestion.indexing import build_qwen_index
from rageval.ingestion.passages import OVERLAP_CHARS, PASSAGE_CHARS, document_passages, text_passages
from rageval.ingestion.streaming import document_batches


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

            fingerprint, content_hashes = fingerprint_corpus([path])
            self.assertEqual(fingerprint, expected.hexdigest())
            path.write_bytes(b"different content")
            with self.assertRaisesRegex(ValueError, "Corpus file changed during indexing"):
                list(read_documents([path], expected_hashes=content_hashes))


class StreamingTests(unittest.TestCase):
    def test_batches_consume_paths_on_demand(self):
        files = [Path(name) for name in ("a.txt", "b.txt", "c.txt")]
        consumed = []

        def paths():
            for path in files:
                consumed.append(path)
                yield path

        batches = document_batches(paths(), 2)
        self.assertEqual(consumed, [])
        self.assertEqual(next(batches), (0, tuple(files[:2])))
        self.assertEqual(consumed, files[:2])
        self.assertEqual(list(batches), [(2, (files[2],))])


class CleaningTests(unittest.TestCase):
    def test_cleaning_preserves_formatting_and_is_idempotent(self):
        raw = "\ufeff\ufeff  PV:VALUE\r\n\r\tcommand\ufeff  \r"
        cleaned = "  PV:VALUE\n\n\tcommand\ufeff  \n"
        self.assertEqual(clean_document(raw), cleaned)
        self.assertEqual(clean_document(cleaned), cleaned)


class DenseIndexTests(unittest.TestCase):
    def test_qwen_resumes_cleaned_batches_in_source_order(self):
        def encode(texts, **kwargs):
            return [[float(text.split()[0])] for text in texts]

        model = Mock(max_seq_length=3)
        model.tokenizer.side_effect = lambda texts, **kwargs: {"input_ids": [text.split() for text in texts]}
        model.encode.side_effect = [[[20], [10]], RuntimeError("interrupted")]

        with TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            paths = [root / name for name in ("a.txt", "b.txt", "c.txt")]
            for path, raw in zip(paths, (b"\xef\xbb\xbf10\r\n  more words here\r", b"20", b"30\r tail")):
                path.write_bytes(raw)
            output = root / "index.npz"
            config = {"dimensions": 1}

            with patch("rageval.ingestion.indexing.CHECKPOINT_SIZE", 2):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    build_qwen_index(model, paths, config, 2, output)
                self.assertFalse(output.exists())
                self.assertEqual(model.encode.call_args_list[0].args[0], ["20", "10\n  more words here\n"])

                model.reset_mock()
                model.encode.side_effect = encode
                vectors, truncated = build_qwen_index(model, paths, config, 2, output)
                self.assertEqual(model.tokenizer.call_count, 1)
                self.assertEqual(model.encode.call_count, 1)
                self.assertEqual(model.encode.call_args.args[0], ["30\n tail"])
                np.testing.assert_array_equal(vectors, [[10], [20], [30]])
                self.assertEqual(truncated, 1)
                with np.load(output) as saved:
                    np.testing.assert_array_equal(saved["filenames"], [path.name for path in paths])

                model.reset_mock()
                cached, cached_truncated = build_qwen_index(model, paths, config, 2, output)
                model.encode.assert_not_called()
                model.tokenizer.assert_not_called()
                np.testing.assert_array_equal(cached, vectors)
                self.assertEqual(cached_truncated, truncated)


class PassageTests(unittest.TestCase):
    def test_shared_passages_preserve_text_and_offsets(self):
        text = "  EPICS PV:EXAMPLE\n" * 100
        passages = list(text_passages("controls/guide.txt", text))
        self.assertGreater(len(passages), 1)
        self.assertEqual(passages[0].text, text[:passages[0].end])
        self.assertIn("  EPICS PV:EXAMPLE\n", passages[0].text)
        self.assertEqual(passages[-1].end, len(text))
        for previous, current in zip(passages, passages[1:]):
            self.assertEqual(current.start, previous.end - OVERLAP_CHARS)
            self.assertEqual(current.text, text[current.start:current.end])
            self.assertLessEqual(len(current.text), PASSAGE_CHARS)
            self.assertEqual(current.id, f"controls/guide.txt#{current.start}")

    def test_passages_keep_overlap_and_tail(self):
        words = [f"word{i}" for i in range(257)]
        first, second = list(document_passages(" ".join(words).upper()))
        self.assertEqual(first.split(), words[:256])
        self.assertEqual(second.split(), words[192:])

    def test_exact_window_and_tokenless_document_have_one_passage(self):
        self.assertEqual(list(document_passages("word " * 256)), [" ".join(["word"] * 256)])
        self.assertEqual(list(document_passages("...")), [""])
