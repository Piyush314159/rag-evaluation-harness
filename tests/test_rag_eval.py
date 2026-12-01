import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from rageval.evaluation.rag import evaluate_generation_case
from rageval.evaluation.reports import save_results
from rageval.generation.pipeline import GenerationPipeline, load_generation_pipeline
from rageval.generation.prompt import INSTRUCTIONS, INSUFFICIENT_EVIDENCE, render_prompt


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


class GenerationPipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = GenerationPipeline("test-model", len, token_count_method="test")

    def test_gemini_routes_the_prompt_and_preserves_citation_checks(self):
        with patch.dict("os.environ", {"RAGEVAL_GENERATOR": "gemini"}):
            pipeline = load_generation_pipeline(Path.cwd())
        self.assertEqual(pipeline.provider, "gemini")
        prepared = pipeline.prepare("What changed?", [("guide.txt", "The timeout changed.")])
        with patch("rageval.generation.pipeline.gemini.generate", return_value={
            "answer": "The timeout changed. [guide.txt]", "model": pipeline.model,
            "finish_reason": "STOP", "input_tokens": 4500,
        }) as generate, patch("rageval.generation.pipeline.ollama.generate") as ollama_generate:
            answer = pipeline.generate(prepared)
        generate.assert_called_once_with(prepared.prompt)
        ollama_generate.assert_not_called()
        self.assertEqual(answer["citations"], ["guide.txt"])
        self.assertEqual(answer["answer_status"], "answered")

        truncated = pipeline.validate_answer(prepared, {**answer, "finish_reason": "MAX_TOKENS"})
        self.assertEqual(truncated["abstention_reason"], "incomplete_answer")

    def test_excluded_sources_cannot_be_cited(self):
        prepared = self.pipeline.prepare(
            "What changed?", [("first.txt", "Fix the timeout."), ("outside.txt", "x" * 4000)],
        )
        self.assertEqual(prepared.sources, (("first.txt", "Fix the timeout."),))
        self.assertNotIn("outside.txt", prepared.prompt)
        self.assertLessEqual(prepared.prompt_tokens, self.pipeline.max_prompt_tokens)
        with patch("rageval.generation.pipeline.ollama.generate", return_value={
            "answer": "Fix the timeout. [first.txt, outside.txt]", "model": "test-model",
        }):
            answer = self.pipeline.generate(prepared)
        self.assertEqual(answer["answer"], INSUFFICIENT_EVIDENCE)
        self.assertEqual(answer["citations"], [])
        self.assertEqual(answer["draft_citations_outside_prompt"], ["outside.txt"])

    def test_blank_evidence_skips_generation(self):
        with patch("rageval.generation.pipeline.ollama.generate") as generate:
            answer = self.pipeline.answer("What changed?", [("empty.txt", " \n")])
        generate.assert_not_called()
        self.assertEqual(answer["abstention_reason"], "no_usable_evidence")

    def test_answer_requires_citations_and_a_complete_response(self):
        prepared = self.pipeline.prepare("What changed?", [("guide.txt", "The timeout changed.")])
        for draft, finish_reason, expected in (
            ("The timeout changed. [guide.txt]", "stop", "answered"),
            ("The timeout changed.", "stop", "insufficient_evidence"),
            ("The timeout changed. [guide.txt]", "length", "insufficient_evidence"),
            (f"The guide mentions a timeout. [guide.txt]\n\n{INSUFFICIENT_EVIDENCE}", "stop", "insufficient_evidence"),
        ):
            with self.subTest(draft=draft, finish_reason=finish_reason), patch(
                "rageval.generation.pipeline.ollama.generate", return_value={
                    "answer": draft, "model": "test-model", "finish_reason": finish_reason,
                },
            ):
                self.assertEqual(self.pipeline.generate(prepared)["answer_status"], expected)
