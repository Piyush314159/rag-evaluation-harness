"""Embedder and vector store for dense TechQA ingestion.

Encode each document as one normalized BGE or Qwen vector, subject to the
model's input limit. Save vectors and matching filenames in NumPy .npz
indexes under indexes/. The source text stays in the corpus.
"""

import hashlib
import json

import numpy as np

from ..files import write_atomic


CHECKPOINT_SIZE = 128
MAX_BATCH_TOKENS = 4096
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_INDEX_NAME = "techqa_qwen3_embedding_06b.npz"


def build_bge_index(model, paths, output):
    dimension = model.get_sentence_embedding_dimension()
    vectors = np.empty((len(paths), dimension), dtype=np.float32)
    filenames = [path.name for path in paths]

    batch_size = 32
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        texts = [path.read_text(encoding="utf-8", errors="replace") for path in batch_paths]
        end = start + len(batch_paths)
        vectors[start:end] = model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
        )
        if start == 0 or end % 1024 == 0 or end == len(paths):
            print(f"Encoded {end:,} / {len(paths):,} documents")

    output.parent.mkdir(exist_ok=True)
    write_atomic(output, lambda stream: np.savez(stream, filenames=filenames, vectors=vectors))
    return vectors.shape


def load_qwen(models_dir, device):
    from sentence_transformers import SentenceTransformer
    import torch

    model_path = models_dir / "Qwen3-Embedding-0.6B"
    revision_path = model_path / ".cache/huggingface/download/model.safetensors.metadata"
    revision = revision_path.read_text().splitlines()[0] if revision_path.is_file() else None
    if revision is not None and revision != QWEN_REVISION:
        raise ValueError(f"Expected Qwen revision {QWEN_REVISION}, found {revision}.")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = SentenceTransformer(
        str(model_path),
        device=device,
        local_files_only=True,
        model_kwargs={"dtype": dtype, "attn_implementation": "sdpa"},
        config_kwargs={"use_cache": False},
    )
    return model, revision


def validate_qwen_query_encoder(model, revision, configuration):
    encoder = (QWEN_MODEL, revision, model.prompts["query"], model.max_seq_length, model.get_embedding_dimension())
    indexed = (
        configuration["model"], configuration["model_revision"], configuration["query_prompt"],
        configuration["max_tokens"], configuration["dimensions"],
    )
    if encoder != indexed:
        raise ValueError("The local Qwen query encoder differs from the saved index configuration.")


def build_qwen_index(model, filenames, texts, configuration, batch_size, output):
    index_key = json.dumps(configuration, sort_keys=True)
    if output.is_file():
        with np.load(output) as saved:
            if saved["configuration"].item() == index_key and np.array_equal(saved["filenames"], filenames):
                print(f"Loaded {output}", flush=True)
                return saved["vectors"], int(saved["truncated_documents"].item())

    cache_key = hashlib.sha256(index_key.encode()).hexdigest()[:16]
    checkpoint_dir = output.parent / f"{output.stem}_{cache_key}.partial"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Group similar-length articles to reduce padding while retaining original row positions.
    lengths = []
    for start in range(0, len(texts), 256):
        tokenized = model.tokenizer(texts[start:start + 256], truncation=False, verbose=False)
        lengths.extend(map(len, tokenized["input_ids"]))
    truncated = sum(length > model.max_seq_length for length in lengths)
    lengths = np.minimum(lengths, model.max_seq_length)
    order = np.argsort(lengths, kind="stable")
    print(f"Documents above the {model.max_seq_length:,}-token limit: {truncated:,}", flush=True)

    dimension = configuration["dimensions"]
    vectors = np.empty((len(texts), dimension), dtype=np.float32)
    for start in range(0, len(order), CHECKPOINT_SIZE):
        rows = order[start:start + CHECKPOINT_SIZE]
        checkpoint = checkpoint_dir / f"{start:05d}.npy"
        if checkpoint.is_file():
            vectors[rows] = np.load(checkpoint)
            continue
        offset = 0
        while offset < len(rows):
            end = min(offset + batch_size, len(rows))
            while end > offset + 1 and (end - offset) * lengths[rows[end - 1]] > MAX_BATCH_TOKENS:
                end -= 1
            batch_rows = rows[offset:end]
            vectors[batch_rows] = model.encode(
                [texts[row] for row in batch_rows],
                batch_size=len(batch_rows),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            offset = end
        if not np.isfinite(vectors[rows]).all():
            raise ValueError(f"Non-finite document embeddings in batch starting at {start}.")
        write_atomic(checkpoint, lambda stream: np.save(stream, vectors[rows]))
        print(f"Encoded {start + len(rows):,}/{len(texts):,} documents", flush=True)

    write_atomic(output, lambda stream: np.savez(
        stream, filenames=filenames, vectors=vectors, configuration=index_key,
        truncated_documents=truncated,
    ))
    return vectors, truncated
