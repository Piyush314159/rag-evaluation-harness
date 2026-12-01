"""Shared prompt preparation and report writing for the generation evaluators."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from build_rag_prompt import REPORTS, ROOT, build_prompt
from rageval.evaluation.reports import save_results
from rageval.evaluation.techqa import load_saved_retrieval
from rageval.evaluation.rag import evaluate_generation_case


MANIFEST = ROOT / "datasets" / "techqa" / "rag_pilot.json"



def run_pilot(provider, model, generate, settings, *, report_dir):
    parser = argparse.ArgumentParser(description=f"Run the TechQA RAG pilot using {provider}.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Read cases from this JSON file.")
    parser.add_argument("--case", help="Run one case by ID. The default runs all pilot cases.")
    parser.add_argument("--output", type=Path, help="Write to a new JSON report, or use a .jsonl path for JSONL.")
    args = parser.parse_args()

    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["case_id"] == args.case]
    if not cases:
        parser.error(f"No matching cases in {args.manifest.name}")

    questions, rankings = load_saved_retrieval(REPORTS)
    prepared = []
    for case in cases:
        question_id = case["question_id"]
        if question_id not in questions or question_id not in rankings:
            parser.error(f"Missing saved question or ranking for {question_id}")
        if set(case["exclude_sources"]) - set(rankings[question_id]):
            parser.error(f"Unknown source exclusion for {case['case_id']}")
        prompt, sources = build_prompt(questions[question_id], rankings[question_id], case["exclude_sources"])
        prepared.append((case, prompt, sources))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or report_dir / f"techqa_rag_{provider}_{timestamp}.json"
    print(f"Report: {output}", flush=True)
    try:
        if args.output is None:
            output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            if output.suffix != ".jsonl":
                stream.write('{"results": []}\n')
    except OSError as exc:
        parser.error(f"Cannot create report: {exc}")
        return
    metadata = {
        "provider": provider,
        "manifest": str(args.manifest),
        "requested_model": model,
        "settings": settings,
    }
    rows = []
    for case, prompt, sources in prepared:
        case_id = case["case_id"]
        print(f"Running {case_id} ({len(sources)} sources) ...", flush=True)
        row = evaluate_generation_case(case, prompt, sources, generate, metadata=metadata)
        rows.append(row)
        save_results(output, rows)
        if row["status"] == "generation_error":
            raise SystemExit(f"{case_id}: {row['error']}. Details saved in {output}.")
        print(row["answer"], flush=True)
    print(f"Saved {len(prepared)} responses for review in {output}")
