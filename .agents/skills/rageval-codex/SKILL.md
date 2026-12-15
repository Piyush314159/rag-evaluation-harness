---
name: rageval-codex
description: Generate a cited RAGEval answer, run a Fujitsu B1 or B4 test case, or evaluate an existing RAGEval answer against its evidence using the project's signed-in Codex CLI.
---

# RAGEval with Codex

Run the project entry point from the RAGEval repository root. Use `.venv/bin/python -m agent.evaluation.case_cli` so the case follows the same Codex adapter and citation validation as the application. The adapter uses the signed-in ChatGPT account. If sign-in is missing, have the user run `codex login` in Terminal.

- For a supplied question and passages, pass a JSON file or pipe JSON into stdin. Provide `question` and `evidence` with exact `passage_id` and `excerpt` values. For an inventory answer, supply evidence rows with `sku` and the relevant record fields.
- When given a case ID and frozen passages, pass the snapshot path and `--case-id ID`. Use `--fact-check` for B1 claims that need a `true`, `false`, or `undetermined` verdict. Keep any `expected_verdict` local for comparison after generation.
- When given a benchmark ID that needs retrieval, use `--b1-case ID` for the scoped document search or `--b4-case ID` for the scoped SQLite lookup.
- To grade a supplied answer, add its `response` object with `outcome`, `message`, and `citations`. Use `--review citation_support` or `--review abstention` and report the rubric label, reason, and any invalid citation IDs.

Return the generated answer, exact citations, and verdict when requested. Surface an `insufficient_evidence` result or provider error as returned. Keep benchmark labels out of the generation and grading payloads, and use the same frozen passages for model comparisons. See [the repository examples](../../../Readme.md#run-one-case-with-codex) for the input shape and terminal commands.
