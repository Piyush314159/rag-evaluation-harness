"""Shared prompt preparation and report writing for the generation evaluators."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path

from build_rag_prompt import REPORTS, ROOT, build_prompt, load_sources
from rageval.evaluation.reports import save_results
from rageval.evaluation.techqa import load_saved_retrieval
from rageval.evaluation.rag import evaluate_generation_case


MANIFEST = ROOT / "datasets" / "techqa" / "rag_pilot.json"



def run_pilot(provider, model, generate, settings, *, report_dir, allow_live_context=False):
    parser = argparse.ArgumentParser(description=f"Run the TechQA RAG pilot using {provider}.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Read cases from this JSON file.")
    parser.add_argument("--case", help="Run one case by ID. The default runs all pilot cases.")
    parser.add_argument("--output", type=Path, help="Write to a new JSON report, or use a .jsonl path for JSONL.")
    if allow_live_context:
        parser.add_argument("--live-context", action="store_true",
                            help="Replay saved rankings using the same excerpt and generation code as /ask.")
    args = parser.parse_args()

    live_pipeline = None
    if allow_live_context and args.live_context:
        from rageval.generation.pipeline import GENERATION_OPTIONS, load_generation_pipeline
        from rageval.retrieval.pipeline import select_excerpt
        from rageval.tokenization import TOKEN

        live_pipeline = load_generation_pipeline(ROOT, provider=provider)
        model = live_pipeline.model
        settings = {
            **settings, "options": settings["options"] | GENERATION_OPTIONS,
            "think": False, "truncate": False, "shift": False,
        }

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
        question = questions[question_id]
        if live_pipeline is None:
            prompt, sources = build_prompt(question, rankings[question_id], case["exclude_sources"])
            prepared.append((case, prompt, sources, generate))
        else:
            sources = load_sources(rankings[question_id], case["exclude_sources"])
            terms = set(TOKEN.findall(question.casefold()))
            context = live_pipeline.prepare(
                question, ((name, select_excerpt(text, terms)) for name, text in sources),
            )
            prepared.append((case, context.prompt, [name for name, _ in context.sources],
                             partial(generate_prepared, live_pipeline, context)))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    variant = "live_" if live_pipeline is not None else ""
    output = args.output or report_dir / f"techqa_rag_{provider}_{variant}{timestamp}.json"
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
    if live_pipeline is not None:
        metadata["context_format"] = "live_excerpts"
    rows = []
    for case, prompt, sources, generate_case in prepared:
        case_id = case["case_id"]
        print(f"Running {case_id} ({len(sources)} sources) ...", flush=True)
        row = evaluate_generation_case(case, prompt, sources, generate_case, metadata=metadata)
        rows.append(row)
        save_results(output, rows)
        if row["status"] == "generation_error":
            raise SystemExit(f"{case_id}: {row['error']}. Details saved in {output}.")
        print(row["answer"], flush=True)
    print(f"Saved {len(prepared)} responses for review in {output}")


def generate_prepared(pipeline, prepared, _prompt):
    generation = pipeline.generate(prepared)
    del generation["sources"]
    return generation
