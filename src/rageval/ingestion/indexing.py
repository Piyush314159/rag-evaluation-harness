"""Embedder and vector store for dense TechQA ingestion.

Stream and clean batches, then encode each document as one normalized BGE
or Qwen vector. Save vectors and matching filenames as NumPy .npz indexes
under indexes/. Qwen checkpoints record each completed group in file order.
"""

import hashlib
import json

import numpy as np

from ..files import write_atomic
from .cleaning import clean_document
from .corpus import fingerprint_corpus, read_documents
from .streaming import document_batches


CHECKPOINT_SIZE = 128
MAX_BATCH_TOKENS = 4096
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_INDEX_NAME = "techqa_qwen3_embedding_06b.npz"
QWEN_INGESTION_VERSION = 3


def build_bge_index(model, paths, output):
    dimension = model.get_sentence_embedding_dimension()
    vectors = np.empty((len(paths), dimension), dtype=np.float32)
    filenames = [path.name for path in paths]

    batch_size = 32
    for start, batch_paths in document_batches(paths, batch_size):
        end = start + len(batch_paths)
        vectors[start:end] = model.encode(
            [clean_document(text) for _, text in read_documents(batch_paths)],
            batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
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


def _encode_qwen_group(model, texts, vectors, batch_size):
    tokenized = model.tokenizer(texts, truncation=False, verbose=False)
    lengths = np.array([len(ids) for ids in tokenized["input_ids"]])
    truncated = int(np.count_nonzero(lengths > model.max_seq_length))
    lengths = np.minimum(lengths, model.max_seq_length)

    # Reduce padding within each checkpoint group while preserving index row order.
    order = np.argsort(lengths, kind="stable")
    offset = 0
    while offset < len(order):
        end = min(offset + batch_size, len(order))
        while end > offset + 1 and (end - offset) * lengths[order[end - 1]] > MAX_BATCH_TOKENS:
            end -= 1
        rows = order[offset:end]
        vectors[rows] = model.encode(
            [texts[row] for row in rows],
            batch_size=len(rows),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        offset = end
    return truncated


def build_qwen_index(model, paths, configuration, batch_size, output):
    if batch_size < 1:
        raise ValueError("Embedding batch size must be positive.")

    filenames = [path.name for path in paths]
    fingerprint, content_hashes = fingerprint_corpus(paths)
    configuration = {
        **configuration,
        "corpus_sha256": fingerprint,
        "ingestion_version": QWEN_INGESTION_VERSION,
        "checkpoint_size": CHECKPOINT_SIZE,
        "batch_size": batch_size,
        "max_padded_batch_tokens": MAX_BATCH_TOKENS,
    }
    index_key = json.dumps(configuration, sort_keys=True)
    if output.is_file():
        with np.load(output) as saved:
            if saved["configuration"].item() == index_key and np.array_equal(saved["filenames"], filenames):
                print(f"Loaded {output}", flush=True)
                return saved["vectors"], int(saved["truncated_documents"].item())

    cache_key = hashlib.sha256(index_key.encode()).hexdigest()[:16]
    checkpoint_dir = output.parent / f"{output.stem}_{cache_key}.partial"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    dimension = configuration["dimensions"]
    vectors = np.empty((len(paths), dimension), dtype=np.float32)
    truncated = 0
    for start, batch_paths in document_batches(paths, CHECKPOINT_SIZE):
        end = start + len(batch_paths)
        batch_vectors = vectors[start:end]
        checkpoint = checkpoint_dir / f"{start:05d}.npz"
        if checkpoint.is_file():
            with np.load(checkpoint) as saved:
                batch_vectors[:] = saved["vectors"]
                truncated += int(saved["truncated_documents"].item())
            continue

        batch_truncated = _encode_qwen_group(
            model,
            [clean_document(text) for _, text in read_documents(batch_paths, expected_hashes=content_hashes)],
            batch_vectors,
            batch_size,
        )
        if not np.isfinite(batch_vectors).all():
            raise ValueError(f"Non-finite document embeddings in batch starting at {start}.")
        write_atomic(checkpoint, lambda stream: np.savez(
            stream, vectors=batch_vectors, truncated_documents=batch_truncated,
        ))
        truncated += batch_truncated
        print(f"Indexed {end:,}/{len(paths):,} documents", flush=True)

    print(f"Documents above the {model.max_seq_length:,}-token limit: {truncated:,}", flush=True)
    write_atomic(output, lambda stream: np.savez(
        stream, filenames=filenames, vectors=vectors, configuration=index_key,
        truncated_documents=truncated,
    ))
    return vectors, truncated
