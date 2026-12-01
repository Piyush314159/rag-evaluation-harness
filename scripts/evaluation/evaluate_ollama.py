"""Run the TechQA RAG pilot with the local Ollama model."""

from build_rag_prompt import REPORTS
from run_rag_pilot import run_pilot
from rageval.generation.ollama import MODEL, SETTINGS, generate

REPORT_DIR = REPORTS / "ollama"


if __name__ == "__main__":
    run_pilot("ollama", MODEL, generate, SETTINGS, report_dir=REPORT_DIR, allow_live_context=True)
