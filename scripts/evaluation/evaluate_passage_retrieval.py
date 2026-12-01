"""Evaluate passage BM25 and its fusion with the saved Qwen candidates."""

import hashlib
import json

from evaluate_hybrid import CANDIDATE_DEPTH, RRF_CONSTANT, reference_rank
from evaluate_qwen import DATA, K, REPORTS, TRACKED_IDS, write_atomic
from rageval.ingestion.corpus import document_paths, read_documents
from rageval.ingestion.passages import OVERLAP_TOKENS, PASSAGE_TOKENS, document_passages
from rageval.retrieval.bm25 import BM25
from rageval.retrieval.fusion import reciprocal_rank_fusion


def build_passage_index(dataset, configuration):
    paths = document_paths(DATA / "corpus")
    names = {path.name for path in paths}
    if len(paths) != dataset["documents"] or len(names) != len(paths):
        raise ValueError("The corpus file count differs from the baseline or filenames are duplicated.")

    digest = hashlib.sha256()
    groups = {}

    def passages():
        for filename, text in read_documents(paths, digest=digest):
            for number, passage in enumerate(document_passages(text)):
                passage_id = f"{filename}#{number}"
                groups[passage_id] = filename
                yield passage_id, passage

    index = BM25(passages(), k1=configuration["k1"], b=configuration["b"])
    if digest.hexdigest() != dataset["corpus_sha256"]:
        raise ValueError("The corpus differs from the baseline.")
    return index, groups, names


def changes(previous, current):
    return {"gained": sorted(current - previous), "lost": sorted(previous - current)}


def main():
    baseline_path = REPORTS / "techqa_hybrid_bm25_qwen.json"
    baseline_bytes = baseline_path.read_bytes()
    baseline = json.loads(baseline_bytes)
    bm25 = json.loads((REPORTS / "techqa_bm25.json").read_text())
    eligible = {row["id"]: row for row in bm25["results"] if row["status"] == "eligible"}
    cases = baseline["results"]
    dataset = bm25["dataset"] | {"eligible_dev_questions": len(eligible)}
    config = baseline["configuration"]
    if (
        baseline["dataset"] != dataset or len(cases) != 141 or len(eligible) != len(cases)
        or {row["id"] for row in cases} != set(eligible)
        or (config["candidate_depth"], config["rank_constant"], config["k"]) != (CANDIDATE_DEPTH, RRF_CONSTANT, K)
        or hashlib.sha256((DATA / "train.json").read_bytes()).hexdigest() != dataset["labels_sha256"]
    ):
        raise ValueError("Expected the original TechQA cases and hybrid settings.")

    index, groups, corpus = build_passage_index(dataset, bm25["configuration"])
    print(f"Indexed {len(groups):,} passages from {len(corpus):,} files.", flush=True)
    results = []
    for number, case in enumerate(cases, start=1):
        case_id = case["id"]
        reference = case["reference"]
        question = eligible[case_id]
        dense = case["qwen_candidates"]
        reference_in_qwen = case["qwen_rank"] if case["qwen_rank"] <= CANDIDATE_DEPTH else None
        if (
            reference != question["reference"] or len(set(dense)) != len(dense) or len(dense) != CANDIDATE_DEPTH
            or not corpus.issuperset(dense) or reference_rank(reference, dense) != reference_in_qwen
        ):
            raise ValueError(f"Invalid saved candidate data for {case_id}.")

        passage_hits = index.search_grouped(question["question"], groups, k=CANDIDATE_DEPTH)
        sparse = [hit.filename for hit in passage_hits]
        fused = reciprocal_rank_fusion(sparse, dense, rank_constant=RRF_CONSTANT)
        results.append({
            "id": case_id, "reference": reference,
            "bm25_document_rank_in_candidates": case["bm25_rank_in_candidates"],
            "bm25_passage_rank_in_candidates": reference_rank(reference, sparse),
            "qwen_rank": case["qwen_rank"],
            "document_hybrid_rank": case["hybrid_rank_in_candidates"],
            "passage_hybrid_rank": reference_rank(reference, fused),
            "bm25_passage_candidates": sparse, "qwen_candidates": dense,
            "passage_hybrid_top5": fused[:K],
        })
        if number % 20 == 0 or number == len(cases):
            print(f"Evaluated {number}/{len(cases)} questions.", flush=True)

    fields = {"bm25_document": "bm25_document_rank_in_candidates", "bm25_passage": "bm25_passage_rank_in_candidates",
              "qwen": "qwen_rank", "document_hybrid": "document_hybrid_rank", "passage_hybrid": "passage_hybrid_rank"}
    hits = {name: {row["id"] for row in results if row[field] is not None and row[field] <= K}
            for name, field in fields.items()}
    metrics = {name: {"hits_at_5": len(ids), "recall_at_5": len(ids) / len(cases)} for name, ids in hits.items()}
    old_pool = {row["id"] for row in results if row["document_hybrid_rank"] is not None}
    new_pool = {row["id"] for row in results if row["passage_hybrid_rank"] is not None}
    pool_changes = changes(old_pool, new_pool)
    top_five_changes = changes(hits["document_hybrid"], hits["passage_hybrid"])
    report = {
        "configuration": {
            "window_tokens": PASSAGE_TOKENS, "overlap_tokens": OVERLAP_TOKENS,
            "tokenizer": bm25["configuration"]["tokenizer"], "passage_count": len(groups),
            "bm25_k1": index.k1, "bm25_b": index.b, "file_score": "maximum BM25 passage score",
            "candidate_depth": CANDIDATE_DEPTH, "rank_constant": RRF_CONSTANT, "k": K,
            "qwen_candidates_report": baseline_path.name,
            "qwen_candidates_report_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        },
        "dataset": dataset, "metrics": metrics,
        "candidate_coverage": {"document_hybrid": len(old_pool), "passage_hybrid": len(new_pool)},
        "candidate_pool_changes": pool_changes, "top_five_changes": top_five_changes,
        "bm25_top_five_changes": changes(hits["bm25_document"], hits["bm25_passage"]),
        "tracked_questions": [next(row for row in results if row["id"] == case_id) for case_id in TRACKED_IDS],
        "results": results,
    }
    output = REPORTS / "techqa_hybrid_bm25_passages_qwen.json"
    write_atomic(output, lambda stream: stream.write((json.dumps(report, indent=2) + "\n").encode()))
    for name, metric in metrics.items():
        print(f"{name.upper()} Recall@{K}: {metric['hits_at_5']}/{len(cases)} = {metric['recall_at_5']:.2%}")
    print(f"Candidate coverage: {len(old_pool)} -> {len(new_pool)} of {len(cases)}")
    print(f"Candidate pool: {len(pool_changes['gained'])} gained, {len(pool_changes['lost'])} lost")
    print(f"Hybrid top five: {len(top_five_changes['gained'])} gained, {len(top_five_changes['lost'])} lost")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
