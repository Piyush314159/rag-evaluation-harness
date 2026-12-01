"""Data cleaning for dense TechQA ingestion.

Remove leading byte-order marks and normalize line endings before embedding.
Preserve document text, indentation, and blank lines.
"""


def clean_document(text: str) -> str:
    """Normalize decoded text so applying the cleanup again has no effect."""
    text = text.lstrip("\ufeff")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text
