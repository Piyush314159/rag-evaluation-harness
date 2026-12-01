import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from rageval.evaluation.rag import evaluate_generation_case
from rageval.evaluation.reports import save_results
from rageval.generation.prompt import INSTRUCTIONS, render_prompt


class RagEvaluationTests(unittest.TestCase):
    def test_prompt_preserves_source_order(self):
        prompt = render_prompt(
            "What changed?",
            [("second.txt", "Second source."), ("first.txt", "First source.")],
        )
        self.assertEqual(
            prompt,
            INSTRUCTIONS
            + "\n\nQuestion:\nWhat changed?\n\nSources:"
            + "\n\n--- second.txt ---\nSecond source."
            + "\n\n--- first.txt ---\nFirst source.\n",
        )

    def test_case_flags_citations_outside_the_prompt(self):
        generate = Mock(return_value={"answer": "See [guide.txt] and [outside.txt]."})
        row = evaluate_generation_case(
            {"case_id": "example"}, "Test prompt", ["guide.txt"], generate,
            metadata={"provider": "mock"},
        )

        generate.assert_called_once_with("Test prompt")
        self.assertEqual(row["status"], "generated")
        self.assertEqual(row["cited_files"], ["guide.txt", "outside.txt"])
        self.assertEqual(row["citations_outside_prompt"], ["outside.txt"])

    def test_case_records_provider_failure(self):
        generate = Mock(side_effect=RuntimeError("simulated outage"))
        row = evaluate_generation_case(
            {"case_id": "example"}, "Test prompt", ["guide.txt"], generate,
            metadata={"provider": "mock"},
        )

        self.assertEqual(row["case_id"], "example")
        self.assertEqual(row["status"], "generation_error")
        self.assertEqual(row["error"], "simulated outage")

    def test_reports_save_each_row_once_in_order(self):
        rows = [{"case_id": "first"}, {"case_id": "second"}]

        with TemporaryDirectory() as directory:
            json_path = Path(directory) / "pilot.json"
            jsonl_path = Path(directory) / "pilot.jsonl"
            for output in (json_path, jsonl_path):
                save_results(output, rows[:1])
                save_results(output, rows)

            self.assertEqual(
                json.loads(json_path.read_text(encoding="utf-8")), {"results": rows}
            )
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], rows)