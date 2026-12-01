"""Data cleaning for dense TechQA ingestion.

Normalize line endings before embedding while preserving the document's text,
indentation, and blank lines.
"""


def clean_document(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")
