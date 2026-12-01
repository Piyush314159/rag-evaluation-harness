"""Run the TechQA BM25 benchmark or inspect the ranking for one question."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]

from rageval.evaluation.techqa import audit_questions
from rageval.ingestion.corpus import document_paths, read_documents
from rageval.retrieval.bm25 import BM25


def index_corpus(folder):
    digest = hashlib.sha256()
    index = BM25(read_documents(document_paths(folder), digest=digest))
    return index, digest.hexdigest()


def score_question(index, question, case):
    hits = index.search(question)
    rank = next((i for i, hit in enumerate(hits, start=1) if hit.filename == case["reference"]), None)
    return {
        "id": case["id"],
        "question": question,
        "status": case["status"],
        "reference": case["reference"],
        "reference_rank_in_top5": rank,
        "top5": [asdict(hit) for hit in hits],
    }


def summarize(results):
    hits = sum(row["reference_rank_in_top5"] is not None for row in results)
    return {"questions": len(results), "hits_at_5": hits,
            "recall_at_5": hits / len(results) if results else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "techqa")
    parser.add_argument("--question-id", help="Show one question and its top five matches.")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "techqa_bm25.json")
    args = parser.parse_args()

    label_data = (args.data_dir / "train.json").read_bytes()
    records = json.loads(label_data)
    questions = {row["id"]: row["question"] for row in records}
    audit = audit_questions(records)
    if args.question_id and args.question_id not in questions:
        parser.error(f"Unknown question ID: {args.question_id}")
    index, corpus_hash = index_corpus(args.data_dir / "corpus")
    missing = {row["reference"] for row in audit if row["reference"]} - set(index.filenames)
    if missing:
        raise ValueError(f"{len(missing)} reference files missing from corpus, including {min(missing)}")

    if args.question_id:
        case = next(row for row in audit if row["id"] == args.question_id)
        result = score_question(index, questions[case["id"]], case)
        print(result["question"])
        print(f"Reference: {case['reference']} | Evaluation category: {case['status']}")
        for rank, hit in enumerate(result["top5"], start=1):
            print(f"{rank}. {hit['filename']}  {hit['score']:.3f}")
        return

    dev = [row for row in audit if row["split"] == "DEV"]
    results = [score_question(index, questions[row["id"]], row) for row in dev if not row["unanswerable"]]
    eligible = [row for row in results if row["status"] == "eligible"]
    report = {
        "configuration": {"model": "BM25", "k1": index.k1, "b": index.b, "k": 5,
                          "unit": "whole document", "tokenizer": "casefold then Unicode word tokens",
                          "query_weighting": "each distinct term once", "tie_break": "filename ascending"},
        "dataset": {"documents": len(index.filenames), "records": len(records),
                    "labels_sha256": hashlib.sha256(label_data).hexdigest(), "corpus_sha256": corpus_hash},
        "dev_categories": dict(sorted(Counter(row["status"] for row in dev).items())),
        "eligible_dev": summarize(eligible),
        "all_answerable_dev": summarize(results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp_path.replace(args.output)
        finally:
            temp_path.unlink(missing_ok=True)
    print(json.dumps({key: report[key] for key in ("dev_categories", "eligible_dev", "all_answerable_dev")}, indent=2))
    print(f"Saved per-question rankings to {args.output}")


if __name__ == "__main__":
    main()
