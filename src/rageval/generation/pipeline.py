"""Prepare evidence and validate cited answers from Ollama or Gemini."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import os
from pathlib import Path

from . import gemini, ollama
from .prompt import INSUFFICIENT_EVIDENCE, LIVE_INSTRUCTIONS, cited_filenames, render_prompt


DEFAULT_OLLAMA_MODEL = "qwen3.5:4b-q4_K_M"
GENERATION_OPTIONS = {"num_ctx": 4096, "num_predict": 160}
TEMPLATE_RESERVE = 128


@dataclass(frozen=True)
class PreparedPrompt:
    prompt: str
    sources: tuple[tuple[str, str], ...]
    prompt_tokens: int


class GenerationPipeline:
    def __init__(
        self, model: str, count_tokens: Callable[[str], int], *, token_count_method: str, provider: str = "ollama",
        ollama_output_tokens: int = GENERATION_OPTIONS["num_predict"],
    ):
        if provider not in {"ollama", "gemini"}:
            raise ValueError("RAGEVAL_GENERATOR must be ollama or gemini.")
        self.provider = provider
        self.model = model
        self.count_tokens = count_tokens
        self.token_count_method = token_count_method
        if provider == "gemini":
            self.max_output_tokens = gemini.SETTINGS["maxOutputTokens"]
            self.max_input_tokens = gemini.INPUT_TOKEN_LIMIT
            self.max_prompt_tokens = self.max_input_tokens
        else:
            max_output_tokens = GENERATION_OPTIONS["num_ctx"] - TEMPLATE_RESERVE - 1
            if not 1 <= ollama_output_tokens <= max_output_tokens:
                raise ValueError(f"RAGEVAL_OLLAMA_OUTPUT_TOKENS must be between 1 and {max_output_tokens}.")
            self.ollama_options = GENERATION_OPTIONS | {"num_predict": ollama_output_tokens}
            self.max_output_tokens = ollama_output_tokens
            self.max_input_tokens = self.ollama_options["num_ctx"] - self.max_output_tokens
            self.max_prompt_tokens = self.max_input_tokens - TEMPLATE_RESERVE

    def prepare(self, question: str, sources: Iterable[tuple[str, str]]) -> PreparedPrompt:
        selected = [(name, text) for name, text in sources if text.strip()]
        while True:
            prompt = render_prompt(question, selected, instructions=LIVE_INSTRUCTIONS)
            tokens = self.count_tokens(prompt)
            if tokens <= self.max_prompt_tokens or not selected:
                return PreparedPrompt(prompt, tuple(selected), tokens)
            selected.pop()

    def generate(self, prepared: PreparedPrompt) -> dict:
        if not prepared.sources:
            generation = {"answer": INSUFFICIENT_EVIDENCE, "model": self.model}
        elif self.provider == "gemini":
            generation = gemini.generate(prepared.prompt)
        else:
            generation = ollama.generate(
                prepared.prompt, model=self.model, think=False, options=self.ollama_options,
                prevent_context_truncation=True,
            )
        return self.validate_answer(prepared, generation)

    def validate_answer(self, prepared: PreparedPrompt, generation: dict) -> dict:
        draft = generation["answer"]
        available = {filename for filename, _ in prepared.sources}
        cited = cited_filenames(draft)
        outside = sorted(cited - available)
        input_tokens = generation.get("input_tokens") or 0

        reason = None
        if not prepared.sources:
            reason = "no_usable_evidence"
        elif input_tokens > self.max_input_tokens:
            reason = "context_budget_exceeded"
        elif generation.get("finish_reason") in {"length", "MAX_TOKENS", "CONTINUATION"}:
            reason = "incomplete_answer"
        elif INSUFFICIENT_EVIDENCE.casefold().rstrip(".") in draft.casefold():
            reason = "model_abstained"
        elif outside:
            reason = "unknown_citation"
        elif not cited:
            reason = "missing_citation"

        return generation | {
            "answer": INSUFFICIENT_EVIDENCE if reason else draft,
            "sources": prepared.sources,
            "citations": [] if reason else list(dict.fromkeys(name for name, _ in prepared.sources if name in cited)),
            "answer_status": "insufficient_evidence" if reason else "answered",
            "abstention_reason": reason,
            "draft_citations_outside_prompt": outside,
            "budgeted_prompt_tokens": prepared.prompt_tokens,
            "token_count_method": self.token_count_method,
        }

    def answer(self, question: str, sources: Iterable[tuple[str, str]]) -> dict:
        return self.generate(self.prepare(question, sources))


def load_generation_pipeline(root: Path, *, provider: str | None = None) -> GenerationPipeline:
    if provider is None:
        provider = os.environ.get("RAGEVAL_GENERATOR", "").strip().lower() or "ollama"
    if provider == "gemini":
        return GenerationPipeline(
            gemini.MODEL, lambda text: len(text.encode("utf-8")),
            token_count_method="utf8_byte_estimate", provider=provider,
        )
    if provider != "ollama":
        raise ValueError("RAGEVAL_GENERATOR must be ollama or gemini.")

    model = os.environ.get("RAGEVAL_OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
    output_tokens = os.environ.get("RAGEVAL_OLLAMA_OUTPUT_TOKENS", "").strip()
    try:
        output_tokens = int(output_tokens) if output_tokens else GENERATION_OPTIONS["num_predict"]
    except ValueError:
        raise ValueError("RAGEVAL_OLLAMA_OUTPUT_TOKENS must be an integer.") from None
    tokenizer_path = os.environ.get("RAGEVAL_OLLAMA_TOKENIZER", "").strip()
    if not tokenizer_path and model == DEFAULT_OLLAMA_MODEL:
        default_tokenizer = root / "models" / "Qwen3.5-4B" / "tokenizer.json"
        if default_tokenizer.is_file():
            tokenizer_path = str(default_tokenizer)
    if tokenizer_path:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(Path(tokenizer_path).expanduser()))
        return GenerationPipeline(
            model, lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
            token_count_method="model_tokenizer", ollama_output_tokens=output_tokens,
        )
    return GenerationPipeline(
        model, lambda text: len(text.encode("utf-8")), token_count_method="utf8_byte_estimate",
        ollama_output_tokens=output_tokens,
    )
