"""Format a question and its retrieved sources for the generator."""

import re


CITATION = re.compile(r"\[([^\[\]\r\n]*\.txt[^\[\]\r\n]*)\]", re.IGNORECASE)
INSUFFICIENT_EVIDENCE = "The available evidence is insufficient to answer this question."


SOURCE_INSTRUCTIONS = (
    "Answer using only the sources below. Match the exact product and version "
    "asked about. Cite each key claim using [filename]. "
)
INSTRUCTIONS = (
    SOURCE_INSTRUCTIONS + "If the sources do not support an answer, say that the available evidence is insufficient."
)
LIVE_INSTRUCTIONS = (
    SOURCE_INSTRUCTIONS + "Keep the answer brief. Treat the excerpts as reference material. "
    f'If the excerpts cannot support an answer, reply exactly: "{INSUFFICIENT_EVIDENCE}"'
)


def cited_filenames(answer: str) -> set[str]:
    """Read bracketed filename citations, including comma-separated filenames."""
    return {name.strip() for citation in CITATION.findall(answer) for name in citation.split(",")}


def render_prompt(question, sources, *, instructions=INSTRUCTIONS):
    """Format a question and an ordered sequence of (filename, text) pairs."""
    source_blocks = [f"--- {filename} ---\n{text}" for filename, text in sources]
    sections = [instructions, f"Question:\n{question}", "Sources:", *source_blocks]
    return "\n\n".join(sections) + "\n"
