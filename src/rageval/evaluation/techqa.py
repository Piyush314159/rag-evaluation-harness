"""Audit TechQA labels and assign each row to a reproducible scoring category."""

from collections import defaultdict
import json
from pathlib import Path


def audit_questions(records: list[dict]) -> list[dict]:
    """Preserve source splits and keep one eligible DEV row per normalized question."""
    groups = defaultdict(list)
    ids = set()
    for row in records:
        question_id = row["id"]
        split = question_id.split("_", 1)[0]
        normalized = " ".join(row["question"].casefold().split())
        if split not in {"TRAIN", "DEV"} or question_id in ids or not normalized:
            raise ValueError(f"Invalid TechQA record: {question_id}")
        ids.add(question_id)
        refs = [context["filename"] for context in row["contexts"]]
        if len(refs) != (0 if row["is_impossible"] else 1):
            raise ValueError(f"Unexpected number of references for {question_id}: {len(refs)}")
        groups[normalized].append((question_id, split, row["is_impossible"], refs))

    audit = []
    for normalized, group in groups.items():
        splits = {item[1] for item in group}
        mixed_labels = len({item[2] for item in group}) > 1
        first_id = min(item[0] for item in group)
        for question_id, split, impossible, refs in sorted(group):
            if split == "TRAIN":
                status = "training"
            elif impossible:
                status = "unanswerable"
            elif "TRAIN" in splits:
                status = "seen_in_train"
            elif mixed_labels:
                status = "conflicting_labels"
            elif question_id != first_id:
                status = "repeated_dev_question"
            else:
                status = "eligible"
            audit.append({
                "id": question_id,
                "split": split,
                "unanswerable": impossible,
                "reference": refs[0] if refs else None,
                "normalized_question": normalized,
                "group_size": len(group),
                "cross_split": len(splits) > 1,
                "mixed_labels": mixed_labels,
                "status": status,
            })
    return sorted(audit, key=lambda row: row["id"])

def load_saved_retrieval(reports_dir: Path):
    """Load TechQA questions and their saved hybrid rankings."""
    bm25 = json.loads((reports_dir / "techqa_bm25.json").read_text())
    hybrid = json.loads((reports_dir / "techqa_hybrid_bm25_qwen.json").read_text())
    questions = {row["id"]: row["question"] for row in bm25["results"]}
    rankings = {row["id"]: row["hybrid_top5"] for row in hybrid["results"]}
    return questions, rankings