import json
from pathlib import Path
import argparse

import numpy as np
from sentence_transformers import SentenceTransformer

root = Path(__file__).resolve().parents[2]


from rageval.retrieval.dense import rank_document_rows

parser = argparse.ArgumentParser(description="Run the TechQA BGE benchmark.")
parser.add_argument("--device", help="Device for encoding queries, such as cpu.")
parser.add_argument(
    "--output",
    type=Path,
    default=root / "reports" / "techqa_dense_bge_small.json",
)
args = parser.parse_args()

# 1. Load the document vectors you already built.
with np.load(root / "indexes" / "techqa_bge_small_512.npz") as index:
    filenames = index["filenames"]
    document_vectors = index["vectors"]

# Load the same evaluation cases that produced the BM25 baseline.
report_path = root / "reports" / "techqa_bm25.json"
bm25_report = json.loads(report_path.read_text())
cases = [row for row in bm25_report["results"] if row["status"] == "eligible"]

model = SentenceTransformer(
    str(root / "models" / "bge-small-en-v1.5"),
    local_files_only=True,
    device=args.device,
)
prefix = "Represent this sentence for searching relevant passages: "
queries = [prefix + case["question"] for case in cases]
query_vectors = model.encode(queries, batch_size=16, normalize_embeddings=True)

rankings = rank_document_rows(query_vectors, document_vectors)
print("Score matrix:", (len(query_vectors), len(document_vectors)))

bm25_hits = set()
dense_hits = set()
results = []

for case, order in zip(cases, rankings, strict=True):
    top_files = filenames[order[:5]].tolist()
    reference = case["reference"]

    if case["reference_rank_in_top5"] is not None:
        bm25_hits.add(case["id"])

    dense_rank = None
    if reference in top_files:
        dense_hits.add(case["id"])
        dense_rank = top_files.index(reference) + 1

    results.append({
        "id": case["id"],
        "reference": reference,
        "bm25_rank_in_top5": case["reference_rank_in_top5"],
        "dense_rank_in_top5": dense_rank,
        "dense_top5": top_files,
    })

total = len(cases)
print(f"BM25 Recall@5:  {len(bm25_hits)}/{total} = {len(bm25_hits) / total:.2%}")
print(f"Dense Recall@5: {len(dense_hits)}/{total} = {len(dense_hits) / total:.2%}")
print("Both found:", len(bm25_hits & dense_hits))
print("Only dense found:", len(dense_hits - bm25_hits))
print("Only BM25 found:", len(bm25_hits - dense_hits))
print("Both missed:", total - len(bm25_hits | dense_hits))

args.output.write_text(json.dumps(results, indent=2) + "\n")