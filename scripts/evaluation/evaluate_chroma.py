"""Compare Chroma Qwen retrieval with exact NumPy on the same TechQA questions."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from evaluate_qwen import INDEXES, K, MODELS, QWEN_INDEX, REPORTS
from rageval.ingestion.chroma_store import CHROMA_DIRECTORY, CHROMA_MANIFEST, PASSAGE_MANIFESTS
from rageval.ingestion.indexing import load_qwen, validate_qwen_query_encoder
from rageval.retrieval.chroma import ChromaIndex
from rageval.retrieval.dense import rank_document_rows


def measure(cases, queries, retrieve):
    retrieve(queries[0])
    times = []
    hits = 0
    for case, query in zip(cases, queries, strict=True):
        start = perf_counter()
        filenames = retrieve(query)
        times.append((perf_counter() - start) * 1000)
        hits += case["reference"] in filenames
    return hits, median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", action="store_true", help="Evaluate the directly indexed Qwen passages.")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()

    bm25 = json.loads((REPORTS / "techqa_bm25.json").read_text())
    cases = [case for case in bm25["results"] if case["status"] == "eligible"]
    manifest_name = PASSAGE_MANIFESTS["qwen"] if args.passages else CHROMA_MANIFEST
    chroma = ChromaIndex(INDEXES / CHROMA_DIRECTORY / manifest_name)
    with np.load(QWEN_INDEX) as saved:
        configuration = json.loads(saved["configuration"].item())
        filenames, vectors = saved["filenames"], saved["vectors"]
    if not cases or configuration["corpus_sha256"] != bm25["dataset"]["corpus_sha256"]:
        raise ValueError("The NumPy index and TechQA benchmark need to use the same corpus.")
    if chroma.configuration["corpus_sha256"] != configuration["corpus_sha256"]:
        raise ValueError("The Chroma and NumPy indexes need to use the same corpus.")

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, revision = load_qwen(MODELS, args.device)
    validate_qwen_query_encoder(model, revision, configuration)
    validate_qwen_query_encoder(model, revision, chroma.configuration)
    queries = model.encode(
        [case["question"] for case in cases], batch_size=8, prompt_name="query",
        normalize_embeddings=True, show_progress_bar=False,
    ).astype(np.float32, copy=False)
    backends = {
        "NumPy whole documents": lambda query: filenames[next(rank_document_rows(query[None, :], vectors))[:K]],
        f"Chroma {chroma.configuration['unit']}": lambda query: [hit.filename for hit in chroma.search(query, k=K)],
    }
    for label, retrieve in backends.items():
        hits, latency = measure(cases, queries, retrieve)
        print(f"{label}: Recall@{K} {hits}/{len(cases)} ({hits / len(cases):.2%}), "
              f"median retrieval {latency:.2f} ms (query embedding excluded)")


if __name__ == "__main__":
    main()
