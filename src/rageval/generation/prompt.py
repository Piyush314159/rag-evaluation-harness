"""Format a question and its retrieved sources for the generator."""

import re


CITATION = re.compile(r"\[([\w.-]+\.txt)\]")


INSTRUCTIONS = (
    "Answer using only the sources below. Match the exact product and version "
    "asked about. Cite each key claim using [filename]. If the sources do not "
    "support an answer, say that the available evidence is insufficient."
)


def render_prompt(question, sources):
    """Format a question and an ordered sequence of (filename, text) pairs."""
    source_blocks = [f"--- {filename} ---\n{text}" for filename, text in sources]
    sections = [INSTRUCTIONS, f"Question:\n{question}", "Sources:", *source_blocks]
    return "\n\n".join(sections) + "\n"
