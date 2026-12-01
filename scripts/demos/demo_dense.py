import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

project_root = Path(__file__).resolve().parents[2]

from rageval.ingestion.corpus import document_paths


data_dir = project_root / "datasets" / "techqa"

filenames = [
    "swg21996508.txt",
    "swg1IT18432.txt",
    "swg1PI06482.txt",
    "swg21515420.txt",
    "swg1JR40856.txt",
    "swg1PM63351.txt",
    "swg1PM86753.txt",
    "swg21966637.txt",
    "swg21648497.txt",
    "swg21675316.txt",
]

documents = []
for filename in filenames:
    path = data_dir / "corpus" / filename
    documents.append(path.read_text(encoding="utf-8", errors="replace"))

records = json.loads((data_dir / "train.json").read_text(encoding="utf-8"))
question_ids = {"TRAIN_Q000", "TRAIN_Q010"}
questions = [row for row in records if row["id"] in question_ids]

print(f"Loaded {len(documents)} documents and {len(questions)} questions.")

for row in questions:
    print(row["id"], row["question"].splitlines()[0])

# 1. Turning documents into vectors
model = SentenceTransformer(
    str(project_root / "models" / "bge-small-en-v1.5"),
    local_files_only=True,
)

document_vectors = model.encode(documents, normalize_embeddings=True)

query_prefix = "Represent this sentence for searching relevant passages: "
query_texts = [query_prefix + row["question"] for row in questions]
query_vectors = model.encode(query_texts, normalize_embeddings=True)

print("Document vectors:", document_vectors.shape)  # (10, 384)
print("Query vectors:", query_vectors.shape)        # (2, 384)

# 2. Compare every question vector with every document vector
scores = query_vectors @ document_vectors.T
print("Similarity scores:", scores.shape)  # (2, 10)]

# 3. Print the rankig of TRAINQ010
query_index = 0
row = questions[query_index]
reference = row["contexts"][0]["filename"]
ranked_indices = scores[query_index].argsort()[::-1]

print(f"\nRanking for {row['id']}")
for rank, doc_index in enumerate(ranked_indices, start=1):
    filename = filenames[doc_index]
    score = scores[query_index, doc_index]
    marker = " <-- labeled reference" if filename == reference else ""
    print(f"{rank:2}. {filename:20} {score:.4f}{marker}")


# 4. Scaling Check: Compare the scores with a scaled version of the vectors
limit = model.max_seq_length
print(f"\nModel input limit: {limit} tokens")

for filename, text in zip(filenames, documents):
    token_ids = model.tokenizer(
        text,
        truncation=False,
        verbose=False,
    )["input_ids"]

    length = len(token_ids)
    print(f"{filename}: {length} tokens, {max(0, length - limit)} beyond limit")

# 5. Batch Run
corpus_paths = document_paths(data_dir / "corpus")

batch_size = 64
truncated_count = 0

for start in range(0, len(corpus_paths), batch_size):
    batch_paths = corpus_paths[start : start + batch_size]
    texts = [
        path.read_text(encoding="utf-8", errors="replace")
        for path in batch_paths
    ]

    lengths = model.tokenizer(
        texts,
        truncation=False,
        padding=False,
        return_length=True,
        verbose=False,
    )["length"]

    truncated_count += sum(length > limit for length in lengths)

total = len(corpus_paths)
print(f"\nCorpus documents: {total:,}")
print(f"Documents over {limit} tokens: {truncated_count:,} ({truncated_count / total:.1%})")
