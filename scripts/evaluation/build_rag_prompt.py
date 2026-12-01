import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from rageval.evaluation.techqa import load_saved_retrieval
from rageval.generation.prompt import render_prompt

REPORTS = ROOT / "reports"
CORPUS = ROOT / "datasets" / "techqa" / "corpus"




def load_sources(filenames, exclusions=()):
    included = [filename for filename in filenames if filename not in exclusions]
    sources = []
    for filename in included:
        text = (CORPUS / filename).read_text(encoding="utf-8", errors="replace")
        sources.append((filename, text))
    return sources


def build_prompt(question, filenames, exclusions=()):
    sources = load_sources(filenames, exclusions)
    return render_prompt(question, sources), [filename for filename, _ in sources]


def main():
    parser = argparse.ArgumentParser(description="Build a TechQA RAG prompt.")
    parser.add_argument("question_id")
    parser.add_argument("--exclude-source", action="append", default=[])
    args = parser.parse_args()

    questions, rankings = load_saved_retrieval(REPORTS)
    if args.question_id not in questions or args.question_id not in rankings:
        parser.error(f"No saved question and hybrid ranking for {args.question_id}")

    prompt, _ = build_prompt(questions[args.question_id], rankings[args.question_id], args.exclude_source)
    print(prompt, end="")


if __name__ == "__main__":
    main()
