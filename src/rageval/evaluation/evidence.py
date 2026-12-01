"""Compare a saved retrieval result with an injected reference excerpt."""

from dataclasses import dataclass
from functools import partial

from ..generation.pipeline import GenerationPipeline, PreparedPrompt
from ..retrieval.excerpts import select_excerpt
from ..tokenization import TOKEN
from .rag import evaluate_generation_case, generate_prepared


@dataclass(frozen=True)
class EvidenceReplay:
    retrieved: PreparedPrompt
    with_reference: PreparedPrompt | None
    skip_reason: str | None


def prepare_evidence_replay(
    pipeline: GenerationPipeline,
    question: str,
    documents: list[tuple[str, str]],
    reference: tuple[str, str] | None,
) -> EvidenceReplay:
    terms = set(TOKEN.findall(question.casefold()))
    retrieved = pipeline.prepare(question, ((name, select_excerpt(text, terms)) for name, text in documents))
    if reference is None:
        return EvidenceReplay(retrieved, None, "reference_excluded")

    filename, text = reference
    if any(name == filename for name, _ in retrieved.sources):
        return EvidenceReplay(retrieved, None, "reference_already_in_prompt")

    excerpt = select_excerpt(text, terms)
    if not excerpt:
        return EvidenceReplay(retrieved, None, "empty_reference_excerpt")

    comparison = pipeline.prepare(question, (*retrieved.sources[:-1], (filename, excerpt)))
    if len(comparison.sources) != max(1, len(retrieved.sources)):
        return EvidenceReplay(retrieved, None, "reference_exceeds_prompt_budget")

    return EvidenceReplay(retrieved, comparison, None)


def evaluate_evidence_arm(pipeline: GenerationPipeline, prepared: PreparedPrompt, *, prepare_only: bool) -> dict:
    generate = None if prepare_only else partial(generate_prepared, pipeline, prepared)
    return evaluate_generation_case(
        {}, prepared.prompt, [name for name, _ in prepared.sources], generate,
        metadata={
            "budgeted_prompt_tokens": prepared.prompt_tokens,
            "token_count_method": pipeline.token_count_method,
        },
    )
