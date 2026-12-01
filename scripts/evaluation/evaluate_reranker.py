"""Rerank the saved BM25 + Qwen candidate pool on TechQA."""

import argparse
import hashlib
import json

from sentence_transformers import CrossEncoder
from evaluate_hybrid import reference_rank
from evaluate_qwen import DATA, K, REPORTS, TRACKED_IDS, read_corpus, write_atomic
from rageval.retrieval.reranking import (
    BATCH_SIZE,
    MAX_TOKENS,
    PASSAGE_OVERLAP,
    PASSAGE_TOKENS,
    rerank_documents,
)
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

def rerank_case(model, case, question, documents, *, passages=False):
    candidates = sorted(set(case["bm25_candidates"]) | set(case["qwen_candidates"]))
    candidate_documents = {filename: documents[filename] for filename in candidates}
    filenames, scored_pairs, passage_details = rerank_documents(
        model, question, candidate_documents, passages=passages
    )

    return {
        "id": case["id"],
        "reference": case["reference"],
        "candidate_count": len(candidates),
        "scored_pairs": scored_pairs,
        "hybrid_rank": case["hybrid_rank_in_candidates"],
        "reranker_rank": reference_rank(case["reference"], filenames),
        "reranked_top5": filenames[:K],
    } | passage_details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked-only", action="store_true", help="Run the two tracked questions.")
    parser.add_argument("--passages", action="store_true", help="Rerank each file by its best passage.")
    args = parser.parse_args()

    hybrid_path = REPORTS / "techqa_hybrid_bm25_qwen.json"
    hybrid_bytes = hybrid_path.read_bytes()
    hybrid_digest = hashlib.sha256(hybrid_bytes).hexdigest()
    hybrid = json.loads(hybrid_bytes)
    bm25 = json.loads((REPORTS / "techqa_bm25.json").read_text())
    eligible = {row["id"]: row for row in bm25["results"] if row["status"] == "eligible"}
    cases = hybrid["results"]
    dataset = bm25["dataset"] | {"eligible_dev_questions": len(eligible)}
    if (
        dataset != hybrid["dataset"]
        or len(cases) != 141
        or len(eligible) != len(cases)
        or {case["id"] for case in cases} != set(eligible)
        or hybrid["configuration"]["k"] != K
        or hashlib.sha256((DATA / "train.json").read_bytes()).hexdigest() != dataset["labels_sha256"]
    ):
        raise ValueError("Expected matching TechQA labels, candidate report, and evaluation cutoff.")

    if args.tracked_only:
        cases = [case for case in cases if case["id"] in TRACKED_IDS]

    whole_path = REPORTS / "techqa_reranker_minilm.json"
    whole_results = {}
    if args.passages:
        whole = json.loads(whole_path.read_text())
        whole_config = whole["configuration"]
        if (
            whole["dataset"] != dataset
            or whole_config["candidate_report_sha256"] != hybrid_digest
            or (whole_config["model"], whole_config["revision"], whole_config["max_tokens_per_pair"],
                whole_config["k"]) != (MODEL, MODEL_REVISION, MAX_TOKENS, K)
        ):
            raise ValueError("The whole-document report does not match the candidate pool or model.")
        whole_results = {row["id"]: row for row in whole["results"]}
        if set(whole_results) != set(eligible):
            raise ValueError("The whole-document report does not cover the original DEV questions.")

    filenames, texts = read_corpus(dataset)
    documents = dict(zip(filenames.tolist(), texts, strict=True))
    model = CrossEncoder(
        MODEL, revision=MODEL_REVISION, max_length=MAX_TOKENS,
        model_kwargs={"use_safetensors": True},
    )

    results = []
    mode = "passages" if args.passages else "whole documents"
    print(f"Reranking {len(cases)} questions on {model.device} using {mode}.", flush=True)
    for index, case in enumerate(cases, start=1):
        source = eligible[case["id"]]
        if source["reference"] != case["reference"]:
            raise ValueError(f"Reference mismatch for {case['id']}.")
        result = rerank_case(model, case, source["question"], documents, passages=args.passages)
        if args.passages:
            result["whole_document_rank"] = whole_results[case["id"]]["reranker_rank"]
        results.append(result)
        if index % 10 == 0 or index == len(cases):
            print(f"Reranked {index}/{len(cases)} questions.", flush=True)

    before = {row["id"] for row in results if row["hybrid_rank"] is not None and row["hybrid_rank"] <= K}
    after = {row["id"] for row in results if row["reranker_rank"] is not None and row["reranker_rank"] <= K}
    gained = sorted(after - before)
    lost = sorted(before - after)
    total = len(results)
    metrics = {
        "hybrid": {"hits_at_5": len(before), "recall_at_5": len(before) / total},
        "reranker": {"hits_at_5": len(after), "recall_at_5": len(after) / total},
    }
    passage_comparison = {}
    if args.passages:
        whole_hits = {row["id"] for row in results
                      if row["whole_document_rank"] is not None and row["whole_document_rank"] <= K}
        metrics["whole_document"] = {"hits_at_5": len(whole_hits), "recall_at_5": len(whole_hits) / total}
        passage_comparison["compared_with_whole_documents"] = {
            "gained": sorted(after - whole_hits), "lost": sorted(whole_hits - after),
        }
    tracked = [row for row in results if row["id"] in TRACKED_IDS]
    for row in tracked:
        if args.passages:
            print(f"{row['id']}: hybrid rank {row['hybrid_rank']}, "
                  f"whole-document rank {row['whole_document_rank']}, passage rank {row['reranker_rank']}")
        else:
            print(f"{row['id']}: reference rank {row['hybrid_rank']} -> {row['reranker_rank']}")
        print("Top five:", row["reranked_top5"])
    for name, metric in metrics.items():
        print(f"{name.replace('_', ' ').capitalize()} Recall@{K}: "
              f"{metric['hits_at_5']}/{total} = {metric['recall_at_5']:.2%}")
    print(f"Scored {sum(row['scored_pairs'] for row in results):,} question–text pairs.")
    if args.passages:
        shortened = [row["id"] for row in results if row["question_tokens_used"] < row["question_tokens_original"]]
        print(f"Questions shortened to fit passage pairs: {len(shortened)}")
    else:
        shortened = []
    print(f"Compared with BM25 + Qwen: {len(gained)} gained, {len(lost)} lost")

    if not args.tracked_only:
        output = REPORTS / "techqa_reranker_minilm_passages.json" if args.passages else whole_path
        passage_config = {"window_tokens": PASSAGE_TOKENS, "overlap_tokens": PASSAGE_OVERLAP,
                          "file_score": "maximum passage score",
                          "question_prefix_limit": MAX_TOKENS - PASSAGE_TOKENS
                          - model.tokenizer.num_special_tokens_to_add(pair=True)} if args.passages else {}
        report = {
            "configuration": {
                "model": MODEL, "revision": MODEL_REVISION, "max_tokens_per_pair": MAX_TOKENS,
                "batch_size": BATCH_SIZE, "device": str(model.device), "k": K,
                "candidate_report": hybrid_path.name,
                "candidate_report_sha256": hybrid_digest, "mode": mode,
            } | passage_config,
            "dataset": dataset,
            "metrics": metrics,
            "gained": gained,
            "lost": lost,
            "tracked_questions": tracked,
            "results": results,
        } | passage_comparison
        if args.passages:
            report["shortened_questions"] = shortened
        write_atomic(output, lambda stream: stream.write((json.dumps(report, indent=2) + "\n").encode()))
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
