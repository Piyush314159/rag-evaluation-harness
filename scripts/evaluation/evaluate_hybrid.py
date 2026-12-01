"""Evaluate equal-weight BM25 + Qwen reciprocal rank fusion on TechQA."""

import hashlib
import json

import numpy as np
import torch

from evaluate_bm25 import index_corpus
from evaluate_qwen import DATA, K, MODELS, QWEN_INDEX, REPORTS, TRACKED_IDS, rank_cases, write_atomic
from rageval.ingestion.indexing import load_qwen, validate_qwen_query_encoder
from rageval.retrieval.fusion import reciprocal_rank_fusion


CANDIDATE_DEPTH = 20
RRF_CONSTANT = 60


def reference_rank(reference, ranking):
    return next((rank for rank, name in enumerate(ranking, 1) if name == reference), None)


def load_rankings(cases, dataset, baseline):
    bm25, corpus_hash = index_corpus(DATA / "corpus")
    if corpus_hash != dataset["corpus_sha256"]:
        raise ValueError("The local corpus differs from the baseline corpus.")
    print("Built the BM25 index.", flush=True)

    with np.load(QWEN_INDEX) as index:
        filenames = index["filenames"]
        vectors = index["vectors"]
        configuration = json.loads(index["configuration"].item())
        truncated = int(index["truncated_documents"].item())
    if configuration | {"k": K, "truncated_documents": truncated} != baseline["configuration"]:
        raise ValueError("Qwen index metadata differs from the baseline report.")
    if not np.array_equal(filenames, bm25.filenames) or vectors.shape != (
        dataset["documents"], configuration["dimensions"]
    ):
        raise ValueError("BM25 and Qwen index rows do not match.")

    device = configuration["device"]
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    model, revision = load_qwen(MODELS, device)
    validate_qwen_query_encoder(model, revision, configuration)

    print(f"Loaded the saved Qwen document vectors. Encoding {len(cases)} queries on {device}.", flush=True)
    query_vectors = model.encode(
        [case["question"] for case in cases], prompt_name="query",
        batch_size=configuration["batch_size"], normalize_embeddings=True, show_progress_bar=False,
    ).astype(np.float32, copy=False)
    qwen_rankings = rank_cases(cases, filenames, query_vectors, vectors, k=CANDIDATE_DEPTH)
    query_encoder = {"device": device, "dtype": str(next(model.parameters()).dtype)}
    return bm25, qwen_rankings, query_encoder, configuration


def main():
    bm25_report = json.loads((REPORTS / "techqa_bm25.json").read_text())
    baseline = json.loads((REPORTS / "techqa_dense_qwen3_embedding_06b.json").read_text())
    cases = [row for row in bm25_report["results"] if row["status"] == "eligible"]
    dataset = bm25_report["dataset"] | {"eligible_dev_questions": len(cases)}
    saved_results = {row["id"]: row for row in baseline["results"]}
    if (dataset != baseline["dataset"] or len(cases) != 141 or bm25_report["configuration"]["k"] != K
        or hashlib.sha256((DATA / "train.json").read_bytes()).hexdigest() != dataset["labels_sha256"]
        or set(saved_results) != {case["id"] for case in cases}):
        raise ValueError("Expected the original TechQA corpus, labels, and eligible questions.")

    bm25, qwen_rankings, query_encoder, configuration = load_rankings(cases, dataset, baseline)
    results = []
    qwen_replay_differences = []
    for case in cases:
        case_id = case["id"]
        reference = case["reference"]
        saved = saved_results[case_id]
        sparse = [hit.filename for hit in bm25.search(case["question"], k=CANDIDATE_DEPTH)]
        qwen_rank, dense = qwen_rankings[case_id]
        if reference != saved["reference"] or sparse[:K] != [hit["filename"] for hit in case["top5"]]:
            raise ValueError(f"BM25 baseline mismatch for {case_id}.")
        if dense[:K] != saved["qwen_top5"]:
            qwen_replay_differences.append(case_id)

        fused = reciprocal_rank_fusion(sparse, dense, rank_constant=RRF_CONSTANT)
        results.append({
            "id": case_id, "reference": reference,
            "bm25_rank_in_candidates": reference_rank(reference, sparse),
            "bge_rank": saved["bge_rank"],
            "qwen_rank": qwen_rank,
            "hybrid_rank_in_candidates": reference_rank(reference, fused),
            "bm25_candidates": sparse, "qwen_candidates": dense,
            "hybrid_top5": fused[:K],
        })

    rank_fields = {"bm25": "bm25_rank_in_candidates", "bge": "bge_rank",
                   "qwen": "qwen_rank", "hybrid": "hybrid_rank_in_candidates"}
    hits = {name: {row["id"] for row in results if row[field] is not None and row[field] <= K}
            for name, field in rank_fields.items()}
    metrics = {name: {"hits_at_5": len(ids), "recall_at_5": len(ids) / len(cases)}
               for name, ids in hits.items()}
    comparisons = {name: {"gained": sorted(hits["hybrid"] - hits[name]),
                          "lost": sorted(hits[name] - hits["hybrid"])}
                   for name in ("bm25", "bge", "qwen")}
    candidates = {row["id"] for row in results if row["hybrid_rank_in_candidates"] is not None}
    tracked = [next(row for row in results if row["id"] == case_id) for case_id in TRACKED_IDS]
    report = {
        "configuration": {"method": "equal-weight reciprocal rank fusion", "candidate_depth": CANDIDATE_DEPTH,
                          "rank_constant": RRF_CONSTANT, "k": K, "tie_break": "filename ascending",
                          "document_unit": "whole document", "qwen_query_encoder": query_encoder,
                          "qwen_document_index": configuration},
        "dataset": dataset, "metrics": metrics, "hybrid_vs": comparisons,
        "reference_in_candidate_union": len(candidates),
        "ranking_misses": sorted(candidates - hits["hybrid"]),
        "candidate_misses": sorted({case["id"] for case in cases} - candidates),
        "qwen_top5_replay_differences": qwen_replay_differences,
        "tracked_questions": tracked, "results": results,
    }
    output = REPORTS / "techqa_hybrid_bm25_qwen.json"
    write_atomic(output, lambda stream: stream.write((json.dumps(report, indent=2) + "\n").encode()))
    for name, metric in metrics.items():
        print(f"{name.upper()} Recall@{K}: {metric['hits_at_5']}/{len(cases)} = {metric['recall_at_5']:.2%}")
    print(f"Reference present in the candidate union: {len(candidates)}/{len(cases)}")
    print(f"Hybrid vs Qwen: {len(comparisons['qwen']['gained'])} gained, {len(comparisons['qwen']['lost'])} lost")
    print(f"Qwen top-five replay differences: {len(qwen_replay_differences)}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
