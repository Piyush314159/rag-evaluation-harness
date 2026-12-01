import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

root = Path(__file__).resolve().parents[2]

# 1. Load the document vectors you already built.
with np.load(root / "indexes" / "techqa_bge_small_512.npz") as index:
    filenames = index["filenames"]
    document_vectors = index["vectors"]

# 2. Load and encode one question using the same model as the documents.
records = json.loads((root / "datasets" / "techqa" / "train.json").read_text())
row = next(record for record in records if record["id"] == "TRAIN_Q010")

model = SentenceTransformer(root / "models" / "bge-small-en-v1.5", local_files_only=True)
prefix = "Represent this sentence for searching relevant passages: "
query_vector = model.encode(prefix + row["question"], normalize_embeddings=True)

# 3. Score every document and sort from highest similarity to lowest.
scores = document_vectors @ query_vector
ranked_indices = np.argsort(-scores, kind="stable")

print(f"Query: {row['id']}")
for rank, index in enumerate(ranked_indices[:5], start=1):
    print(f"{rank}. {filenames[index]}  {scores[index]:.4f}")

# 4. Look up the labeled reference only after ranking.
reference = row["contexts"][0]["filename"]
ranked_filenames = filenames[ranked_indices].tolist()
reference_rank = ranked_filenames.index(reference) + 1
print(f"Reference: {reference} | Rank: {reference_rank} of {len(filenames):,}")
