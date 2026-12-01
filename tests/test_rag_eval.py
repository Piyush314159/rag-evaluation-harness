import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from rageval.evaluation.evidence import evaluate_evidence_arm, prepare_evidence_replay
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

    def test_ollama_output_budget_controls_prompt_space_and_generation(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {
            "RAGEVAL_OLLAMA_OUTPUT_TOKENS": "320", "RAGEVAL_OLLAMA_TOKENIZER": "",
        }):
            pipeline = load_generation_pipeline(Path(directory), provider="ollama")
        self.assertEqual(pipeline.max_prompt_tokens, self.pipeline.max_prompt_tokens - 160)
        with patch("rageval.generation.pipeline.ollama.generate", return_value={
            "answer": "The timeout changed. [guide.txt]", "model": pipeline.model,
        }) as generate:
            pipeline.answer("What changed?", [("guide.txt", "The timeout changed.")])
        self.assertEqual(generate.call_args.kwargs["options"]["num_predict"], 320)

    def test_invalid_ollama_output_budgets_are_rejected(self):
        for limit in ("0", "4096", "three hundred"):
            with self.subTest(limit=limit), patch.dict("os.environ", {
                "RAGEVAL_OLLAMA_OUTPUT_TOKENS": limit, "RAGEVAL_OLLAMA_TOKENIZER": "",
            }), self.assertRaisesRegex(ValueError, "RAGEVAL_OLLAMA_OUTPUT_TOKENS"):
                load_generation_pipeline(Path("/tmp"), provider="ollama")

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


class EvidenceReplayTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = GenerationPipeline("test-model", len, token_count_method="test")
        self.question = "What changed?"
        self.ranked = [("first.txt", "First excerpt."), ("second.txt", "Second excerpt.")]
        self.reference = ("reference.txt", "The timeout changed.")

    def test_reference_replaces_only_the_last_budgeted_source(self):
        self.pipeline.max_prompt_tokens = self.pipeline.prepare(
            self.question, [self.ranked[0], self.reference],
        ).prompt_tokens
        documents = [*self.ranked, self.reference]
        replay = prepare_evidence_replay(self.pipeline, self.question, documents, self.reference)
        self.assertEqual(replay.retrieved.sources, tuple(self.ranked))
        self.assertIsNotNone(replay.with_reference)
        self.assertEqual(replay.with_reference.sources, (self.ranked[0], self.reference))
        self.assertIsNone(replay.skip_reason)

    def test_replay_skips_unchanged_or_unmatched_prompts(self):
        self.pipeline.max_prompt_tokens = 500
        for reference, reason in (
            (None, "reference_excluded"),
            (self.ranked[0], "reference_already_in_prompt"),
            (("blank.txt", " "), "empty_reference_excerpt"),
            (("large.txt", "x" * 500), "reference_exceeds_prompt_budget"),
        ):
            with self.subTest(reason=reason):
                replay = prepare_evidence_replay(self.pipeline, self.question, self.ranked, reference)
                self.assertIsNone(replay.with_reference)
                self.assertEqual(replay.skip_reason, reason)

    def test_prepare_only_skips_generation_and_live_replay_validates_citations(self):
        replay = prepare_evidence_replay(self.pipeline, self.question, self.ranked, self.reference)
        with patch("rageval.generation.pipeline.ollama.generate", return_value={
            "answer": "The timeout changed. [reference.txt]", "model": "test-model",
        }) as generate:
            draft = evaluate_evidence_arm(self.pipeline, replay.with_reference, prepare_only=True)
            generate.assert_not_called()
            baseline = evaluate_evidence_arm(self.pipeline, replay.retrieved, prepare_only=False)
            comparison = evaluate_evidence_arm(self.pipeline, replay.with_reference, prepare_only=False)

        self.assertEqual(draft["status"], "prepared")
        self.assertEqual(draft["prompt_sha256"], comparison["prompt_sha256"])
        self.assertEqual(draft["source_files"], ["first.txt", "reference.txt"])
        self.assertEqual(baseline["abstention_reason"], "unknown_citation")
        self.assertEqual(comparison["answer_status"], "answered")
        self.assertGreaterEqual(comparison["generation_latency_ms"], 0)
