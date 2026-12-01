"""Diagnose missed TechQA evidence using the production answer pipeline."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from build_rag_prompt import REPORTS, ROOT, load_sources
from rageval.evaluation.evidence import evaluate_evidence_arm, prepare_evidence_replay
from rageval.evaluation.reports import save_results
from rageval.evaluation.techqa import load_saved_retrieval
from rageval.generation.pipeline import load_generation_pipeline


MANIFEST = ROOT / "datasets" / "techqa" / "rag_eval_24_draft.json"


def prepare_cases(pipeline, cases, questions, rankings):
    prepared = []
    for case in cases:
        case_id = case["case_id"]
        question_id = case["question_id"]
        if question_id not in questions or question_id not in rankings:
            raise ValueError(f"Missing saved question or ranking for {question_id}")

        filename = case["reference_file"]
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".txt"):
            raise ValueError(f"Invalid reference filename for {case_id}")
        ranked_files = rankings[question_id]
        exclusions = set(case["exclude_sources"])
        if exclusions - set(ranked_files):
            raise ValueError(f"Unknown source exclusion for {case_id}")

        filenames = dict.fromkeys([*ranked_files, filename])
        source_texts = dict(load_sources(filenames, exclusions))
        retrieved = [(name, source_texts[name]) for name in ranked_files if name in source_texts]
        reference = (filename, source_texts[filename]) if filename in source_texts else None
        replay = prepare_evidence_replay(pipeline, questions[question_id], retrieved, reference)
        prepared.append((case, ranked_files, replay))
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["ollama", "gemini"], default="ollama")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--case", action="append", help="Run a case by ID. Repeat for multiple cases.")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare both prompts without calling the model.")
    parser.add_argument("--output", type=Path, help="Write a new JSON or JSONL report.")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or REPORTS / args.provider / f"techqa_rag_{args.provider}_evidence_{timestamp}.json"
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        cases = {case["case_id"]: case for case in manifest}
        if not cases or len(cases) != len(manifest):
            raise ValueError("The manifest must contain cases with unique IDs.")
        requested_cases = list(dict.fromkeys(args.case)) if args.case else list(cases)
        if missing := set(requested_cases) - cases.keys():
            raise ValueError(f"Unknown case IDs: {', '.join(sorted(missing))}")
        pipeline = load_generation_pipeline(ROOT, provider=args.provider)
        prepared = prepare_cases(pipeline, [cases[case_id] for case_id in requested_cases],
                                 *load_saved_retrieval(REPORTS))

        if args.output is None:
            output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            if output.suffix != ".jsonl":
                stream.write('{"results": []}\n')
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(f"Report: {output}", flush=True)
    rows = []
    transitions = Counter()
    for case, ranked_files, replay in prepared:
        case_id = case["case_id"]
        print(f"Running {case_id} ...", flush=True)
        baseline = evaluate_evidence_arm(pipeline, replay.retrieved, prepare_only=args.prepare_only)
        comparison = None
        error = baseline.get("error")
        if error is None and replay.with_reference is not None:
            comparison = evaluate_evidence_arm(pipeline, replay.with_reference, prepare_only=args.prepare_only)
            error = comparison.get("error")
            if error is None and not args.prepare_only:
                transitions[baseline["answer_status"], comparison["answer_status"]] += 1

        rows.append({
            "case_id": case_id,
            "question_id": case["question_id"],
            "reference_file": case["reference_file"],
            "reference_in_saved_ranking": case["reference_file"] in ranked_files,
            "saved_ranking": ranked_files,
            "excluded_sources": case["exclude_sources"],
            "retrieved_full_document_expected_behavior": case["expected_behavior"],
            "manifest": str(args.manifest),
            "provider": pipeline.provider,
            "requested_model": pipeline.model,
            "output_token_limit": pipeline.max_output_tokens,
            "retrieved": baseline,
            "with_reference": comparison,
            "replay_skip_reason": "retrieved_generation_error" if baseline.get("error") else replay.skip_reason,
        })
        save_results(output, rows)
        if error is not None:
            raise SystemExit(f"{case_id}: {error}. Details saved in {output}.")

    pairs = sum(row["with_reference"] is not None for row in rows)
    print(f"{'Prepared' if args.prepare_only else 'Ran'} {pairs} reference comparisons across {len(rows)} cases.")
    for (before, after), count in sorted(transitions.items()):
        print(f"  {before} -> {after}: {count}")


if __name__ == "__main__":
    main()
