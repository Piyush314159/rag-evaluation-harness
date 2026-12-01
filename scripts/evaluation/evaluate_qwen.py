"""Compare Recall@5 with the TechQA baselines using the saved Qwen index."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
import torch


ROOT = Path(__file__).resolve().parents[2]

from rageval.files import write_atomic
from rageval.ingestion.corpus import document_paths, read_documents
from rageval.ingestion.indexing import QWEN_INDEX_NAME, load_qwen, validate_qwen_query_encoder
from rageval.retrieval.dense import rank_document_rows


DATA = ROOT / "datasets" / "techqa"
MODELS = ROOT / "models"
INDEXES = ROOT / "indexes"
REPORTS = ROOT / "reports"
QWEN_INDEX = INDEXES / QWEN_INDEX_NAME
QWEN_BUILD_COMMAND = "python -m rageval.ingestion.build_qwen_index --numpy"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
TRACKED_IDS = ("DEV_Q043", "DEV_Q021")
K = 5


def read_corpus(expected):
    paths = document_paths(DATA / "corpus")
    filenames = []
    texts = []
    digest = hashlib.sha256()
    for filename, text in read_documents(paths, digest=digest):
        filenames.append(filename)
        texts.append(text)
    if len(paths) != expected["documents"] or digest.hexdigest() != expected["corpus_sha256"]:
        raise ValueError("The corpus differs from the BM25 benchmark.")
    return np.asarray(filenames), texts


def rank_cases(cases, filenames, query_vectors, vectors, k=K):
    filename_rows = {filename: i for i, filename in enumerate(filenames)}
    rankings = rank_document_rows(query_vectors, vectors)
    ranks = {}
    for case, order in zip(cases, rankings, strict=True):
        reference_row = filename_rows[case["reference"]]
        rank = int(np.flatnonzero(order == reference_row)[0]) + 1
        ranks[case["id"]] = (rank, filenames[order[:k]].tolist())
    return ranks


def bge_ranks(cases, filenames, k=K):
    with np.load(INDEXES / "techqa_bge_small_512.npz") as index:
        if not np.array_equal(filenames, index["filenames"]):
            raise ValueError("BGE was indexed with a different set or order of documents.")
        vectors = index["vectors"]
    model = SentenceTransformer(
        str(MODELS / "bge-small-en-v1.5"), device="cpu", local_files_only=True,
    )
    queries = model.encode(
        [BGE_PREFIX + case["question"] for case in cases],
        batch_size=16, normalize_embeddings=True, show_progress_bar=False,
    )
    ranks = rank_cases(cases, filenames, queries, vectors, k=k)
    baseline = json.loads((REPORTS / "techqa_dense_bge_small.json").read_text())
    if {row["id"]: row["dense_top5"] for row in baseline} != {
        case_id: candidates[:K] for case_id, (_, candidates) in ranks.items()
    }:
        raise ValueError("The BGE replay differs from the saved top-five results.")
    return ranks


def make_report(cases, qwen, bge, dataset, configuration, truncated):
    results = []
    for case in cases:
        case_id = case["id"]
        results.append({
            "id": case_id,
            "reference": case["reference"],
            "bm25_rank_in_top5": case["reference_rank_in_top5"],
            "bge_rank": bge[case_id][0],
            "qwen_rank": qwen[case_id][0],
            "bge_top5": bge[case_id][1],
            "qwen_top5": qwen[case_id][1],
        })
    bm25_hits = {row["id"] for row in results if row["bm25_rank_in_top5"] is not None}
    bge_hits = {row["id"] for row in results if row["bge_rank"] <= K}
    qwen_hits = {row["id"] for row in results if row["qwen_rank"] <= K}
    metrics = {}
    for name, hits in (("bm25", bm25_hits), ("bge", bge_hits), ("qwen", qwen_hits)):
        metrics[name] = {"hits_at_5": len(hits), "recall_at_5": len(hits) / len(cases)}
    return {
        "configuration": configuration | {"k": K, "truncated_documents": truncated},
        "dataset": dataset | {"eligible_dev_questions": len(cases)},
        "metrics": metrics,
        "qwen_vs_bge": {"gained": sorted(qwen_hits - bge_hits), "lost": sorted(bge_hits - qwen_hits)},
        "qwen_vs_bm25": {"gained": sorted(qwen_hits - bm25_hits), "lost": sorted(bm25_hits - qwen_hits)},
        "tracked_questions": [next(row for row in results if row["id"] == case_id) for case_id in TRACKED_IDS],
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"),
                        help="Device for encoding queries. Defaults to the index device when available.")
    parser.add_argument("--batch-size", type=int, help="Query batch size. Defaults to the index batch size.")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch cannot access the Mac GPU from this process.")
    if not QWEN_INDEX.is_file():
        parser.error(f"Missing Qwen index at {QWEN_INDEX}. Run {QWEN_BUILD_COMMAND} first.")

    bm25 = json.loads((REPORTS / "techqa_bm25.json").read_text())
    cases = [row for row in bm25["results"] if row["status"] == "eligible"]
    dataset = bm25["dataset"]
    labels_digest = hashlib.sha256((DATA / "train.json").read_bytes()).hexdigest()
    if labels_digest != dataset["labels_sha256"] or len(cases) != 141 or bm25["configuration"]["k"] != K:
        raise ValueError("Expected the original TechQA labels, 141 eligible questions, and cutoff of five.")
    filenames, _ = read_corpus(dataset)
    with np.load(QWEN_INDEX) as index:
        configuration = json.loads(index["configuration"].item())
        truncated = int(index["truncated_documents"].item())
        vectors = index["vectors"]
        if (
            configuration["corpus_sha256"] != dataset["corpus_sha256"]
            or not np.array_equal(filenames, index["filenames"])
            or vectors.shape != (len(filenames), configuration["dimensions"])
        ):
            raise ValueError(f"The Qwen index does not match the TechQA corpus. Run {QWEN_BUILD_COMMAND}.")
    bge = bge_ranks(cases, filenames)
    print("Reproduced the saved BGE rankings.", flush=True)

    device = args.device or configuration["device"]
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    batch_size = args.batch_size or configuration["batch_size"]
    model, revision = load_qwen(MODELS, device)
    validate_qwen_query_encoder(model, revision, configuration)
    print(f"Loaded Qwen index. Encoding {len(cases)} queries on {device}.", flush=True)
    queries = model.encode(
        [case["question"] for case in cases], prompt_name="query",
        batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
    ).astype(np.float32, copy=False)
    qwen = rank_cases(cases, filenames, queries, vectors)
    report = make_report(cases, qwen, bge, dataset, configuration, truncated)
    report["qwen_query_encoder"] = {
        "device": device, "dtype": str(next(model.parameters()).dtype), "batch_size": batch_size,
    }
    output = REPORTS / "techqa_dense_qwen3_embedding_06b.json"
    write_atomic(output, lambda stream: stream.write((json.dumps(report, indent=2) + "\n").encode()))
    for name, metrics in report["metrics"].items():
        print(f"{name.upper()} Recall@5: {metrics['hits_at_5']}/{len(cases)} = {metrics['recall_at_5']:.2%}")
    for row in report["tracked_questions"]:
        print(f"{row['id']} | {row['reference']} | BGE rank {row['bge_rank']} | Qwen rank {row['qwen_rank']}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
