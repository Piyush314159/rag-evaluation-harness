"""Fuse BGE and Qwen rankings using the saved Qwen candidates from the first hybrid run."""

import hashlib
import json

import numpy as np

from evaluate_hybrid import CANDIDATE_DEPTH, RRF_CONSTANT, reciprocal_rank_fusion, reference_rank
from evaluate_qwen import DATA, K, QWEN_INDEX, REPORTS, TRACKED_IDS, bge_ranks, write_atomic


def main():
    previous_report = REPORTS / "techqa_hybrid_bm25_qwen.json"
    previous_bytes = previous_report.read_bytes()
    previous = json.loads(previous_bytes)
    bm25 = json.loads((REPORTS / "techqa_bm25.json").read_text())
    cases = [case for case in bm25["results"] if case["status"] == "eligible"]
    dataset = bm25["dataset"] | {"eligible_dev_questions": len(cases)}
    cached = {row["id"]: row for row in previous["results"]}
    configuration = previous["configuration"]
    depth = configuration["candidate_depth"]
    if (
        previous["dataset"] != dataset
        or len(cases) != 141
        or len(cached) != len(previous["results"])
        or set(cached) != {case["id"] for case in cases}
        or hashlib.sha256((DATA / "train.json").read_bytes()).hexdigest() != dataset["labels_sha256"]
        or (depth, configuration["rank_constant"], configuration["k"]) != (CANDIDATE_DEPTH, RRF_CONSTANT, K)
    ):
        raise ValueError("Expected the original TechQA cases and the BM25 + Qwen fusion settings.")

    with np.load(QWEN_INDEX) as index:
        filenames = index["filenames"]
        if json.loads(index["configuration"].item()) != configuration["qwen_document_index"]:
            raise ValueError("The Qwen index differs from the one used for the saved candidates.")
    corpus = set(filenames.tolist())
    for case in cases:
        row = cached[case["id"]]
        candidates = row["qwen_candidates"]
        expected_rank = row["qwen_rank"] if row["qwen_rank"] <= depth else None
        if (
            row["reference"] != case["reference"]
            or len(candidates) != depth
            or len(set(candidates)) != depth
            or not corpus.issuperset(candidates)
            or reference_rank(case["reference"], candidates) != expected_rank
        ):
            raise ValueError(f"Invalid saved Qwen candidates for {case['id']}.")

    print(f"Reusing saved Qwen candidates. Encoding {len(cases)} BGE queries.", flush=True)
    bge = bge_ranks(cases, filenames, k=depth)
    results = []
    for case in cases:
        case_id = case["id"]
        reference = case["reference"]
        row = cached[case_id]
        bge_rank, bge_candidates = bge[case_id]
        qwen_candidates = row["qwen_candidates"]
        fused = reciprocal_rank_fusion(bge_candidates, qwen_candidates, rank_constant=RRF_CONSTANT)
        results.append({
            "id": case_id, "reference": reference,
            "bge_rank": bge_rank, "qwen_rank": row["qwen_rank"],
            "bm25_qwen_rank_in_candidates": row["hybrid_rank_in_candidates"],
            "hybrid_rank_in_candidates": reference_rank(reference, fused),
            "bge_candidates": bge_candidates, "qwen_candidates": qwen_candidates,
            "hybrid_top5": fused[:K],
        })

    rank_fields = {"bge": "bge_rank", "qwen": "qwen_rank", "bm25_qwen": "bm25_qwen_rank_in_candidates",
                   "bge_qwen": "hybrid_rank_in_candidates"}
    hits = {name: {row["id"] for row in results if row[field] is not None and row[field] <= K}
            for name, field in rank_fields.items()}
    metrics = {name: {"hits_at_5": len(ids), "recall_at_5": len(ids) / len(cases)}
               for name, ids in hits.items()}
    hybrid_hits = hits["bge_qwen"]
    comparisons = {name: {"gained": sorted(hybrid_hits - ids), "lost": sorted(ids - hybrid_hits)}
                   for name, ids in hits.items() if name != "bge_qwen"}
    covered = {row["id"] for row in results if row["hybrid_rank_in_candidates"] is not None}
    tracked = [next(row for row in results if row["id"] == case_id) for case_id in TRACKED_IDS]
    report = {
        "configuration": configuration | {
            "retrievers": ["BGE Small", "Qwen3-Embedding-0.6B"],
            "qwen_candidates_report": previous_report.name,
            "qwen_candidates_report_sha256": hashlib.sha256(previous_bytes).hexdigest(),
        },
        "dataset": dataset, "metrics": metrics, "hybrid_vs": comparisons,
        "reference_in_candidate_union": len(covered),
        "ranking_misses": sorted(covered - hybrid_hits),
        "candidate_misses": sorted(set(cached) - covered),
        "tracked_questions": tracked, "results": results,
    }
    output = REPORTS / "techqa_hybrid_bge_qwen.json"
    write_atomic(output, lambda stream: stream.write((json.dumps(report, indent=2) + "\n").encode()))
    for name, metric in metrics.items():
        print(f"{name.upper()} Recall@{K}: {metric['hits_at_5']}/{len(cases)} = {metric['recall_at_5']:.2%}")
    print(f"Reference present in the candidate union: {len(covered)}/{len(cases)}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
