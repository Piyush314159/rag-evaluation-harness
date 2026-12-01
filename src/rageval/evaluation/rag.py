"""Evaluate one RAG generation case."""

import hashlib
from time import perf_counter

from ..generation.prompt import cited_filenames


def evaluate_generation_case(case, prompt, sources, generate, *, metadata):
    row = case | metadata | {
        "source_files": sources,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    if generate is None:
        return row | {"status": "prepared"}

    started = perf_counter()
    try:
        generation = generate(prompt)
        row["generation_latency_ms"] = (perf_counter() - started) * 1000
        row |= generation
        row["status"] = "generated"
        citations = sorted(cited_filenames(generation["answer"]))
        row["cited_files"] = citations
        row["citations_outside_prompt"] = sorted(set(citations) - set(sources))
        row["review"] = {
            "expected_behavior_met": None,
            "answer_correct": None,
            "citations_supported": None,
        }
    except (RuntimeError, ValueError, KeyError) as exc:
        row |= {
            "status": "generation_error", "error": str(exc),
            "generation_latency_ms": (perf_counter() - started) * 1000,
        }

    return row


def generate_prepared(pipeline, prepared, _prompt):
    generation = pipeline.generate(prepared)
    del generation["sources"]
    return generation
