"""Evaluate one RAG generation case."""

import hashlib
import re

CITATION = re.compile(r"\[([\w.-]+\.txt)\]")


def evaluate_generation_case(case, prompt, sources, generate, *, metadata):
    row = case | metadata | {
        "source_files": sources,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }

    try:
        generation = generate(prompt)
        row |= generation
        row["status"] = "generated"
        citations = sorted(set(CITATION.findall(generation["answer"])))
        row["cited_files"] = citations
        row["citations_outside_prompt"] = sorted(set(citations) - set(sources))
        row["review"] = {
            "expected_behavior_met": None,
            "answer_correct": None,
            "citations_supported": None,
        }
    except (RuntimeError, ValueError, KeyError) as exc:
        row |= {"status": "generation_error", "error": str(exc)}

    return row