"""Run the TechQA RAG pilot with the Gemini API."""

from build_rag_prompt import REPORTS
from run_rag_pilot import run_pilot
from rageval.generation.gemini import MODEL, SETTINGS, generate

REPORT_DIR = REPORTS / "gemini"


if __name__ == "__main__":
    run_pilot("gemini", MODEL, generate, SETTINGS, report_dir=REPORT_DIR)