"""Coordinate TechQA passage indexing and the historical NumPy benchmarks.

Stream and clean batches, then encode each document as one normalized BGE
or Qwen vector. Save vectors and matching filenames as NumPy .npz indexes
under indexes/. Qwen checkpoints record each completed group in file order.
"""

import hashlib
import json

import numpy as np

from ..files import write_atomic
from ..retrieval.bm25 import BM25
from .cleaning import clean_document
from .corpus import document_paths, fingerprint_corpus, read_documents
from .passages import OVERLAP_CHARS, PASSAGE_CHARS, text_passages
from .streaming import document_batches


CHECKPOINT_SIZE = 128
MAX_BATCH_TOKENS = 4096
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_INDEX_NAME = "techqa_qwen3_embedding_06b.npz"
QWEN_INGESTION_VERSION = 3
PASSAGE_INGESTION_VERSION = 1
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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


def load_bge(models_dir, device=None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(models_dir / "bge-small-en-v1.5"), device=device, local_files_only=True,
    )


def bge_revision(models_dir):
    with (models_dir / "bge-small-en-v1.5" / "model.safetensors").open("rb") as weights:
        return hashlib.file_digest(weights, "sha256").hexdigest()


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


def build_chroma_passages(model, model_key, configuration, corpus_dir, store_dir, batch_size):
    """Embed passage batches directly into a versioned Chroma collection."""
    from .chroma_store import PASSAGE_MANIFESTS, collection_identity, create_collection, open_store, write_manifest

    if batch_size < 1:
        raise ValueError("Embedding batch size must be positive.")
    paths = document_paths(corpus_dir)
    if not paths:
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}.")

    fingerprint, content_hashes = fingerprint_corpus(paths)
    configuration = {
        **configuration,
        "unit": "passage",
        "corpus_sha256": fingerprint,
        "ingestion_version": PASSAGE_INGESTION_VERSION,
        "passage_chars": PASSAGE_CHARS,
        "overlap_chars": OVERLAP_CHARS,
        "batch_size": batch_size,
    }
    sources = [path.relative_to(corpus_dir).as_posix() for path in paths]
    identity = collection_identity(configuration, sources)
    name = f"techqa-{model_key}-passages-{identity[:24]}"
    manifest_path = store_dir / PASSAGE_MANIFESTS[model_key]

    client = open_store(store_dir)
    collection = create_collection(client, name, identity, fingerprint)
    if manifest_path.is_file():
        current = json.loads(manifest_path.read_text())
        if current["collection"] == name and current["records"] == collection.count():
            return manifest_path

    batch_size = min(batch_size, client.get_max_batch_size())
    count = 0

    def passages():
        for path, (_, text) in zip(paths, read_documents(paths, expected_hashes=content_hashes), strict=True):
            source = path.relative_to(corpus_dir).as_posix()
            yield from text_passages(source, clean_document(text))

    for start, batch in document_batches(passages(), batch_size):
        count = start + len(batch)
        ids = [passage.id for passage in batch]
        saved = set(collection.get(ids=ids, include=[])["ids"])
        pending = [passage for passage in batch if passage.id not in saved]
        if not pending:
            continue
        texts = [passage.text for passage in pending]
        vectors = np.asarray(model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
        ), dtype=np.float32)
        if vectors.shape != (len(pending), configuration["dimensions"]) or not np.isfinite(vectors).all():
            raise ValueError("The embedding model returned invalid passage vectors.")
        collection.upsert(
            ids=[passage.id for passage in pending], embeddings=vectors, documents=texts,
            metadatas=[{
                "source": passage.source, "filename": passage.filename,
                "start": passage.start, "end": passage.end,
            } for passage in pending],
        )
        if start // 2048 != count // 2048:
            print(f"Indexed {count:,} passages", flush=True)
    if not count or collection.count() != count:
        raise ValueError("The Chroma collection did not contain the expected passages.")

    write_manifest(manifest_path, {"collection": name, "records": count, "configuration": configuration})
    return manifest_path


def build_passage_bm25(passages):
    """Build a keyword index and parent-source map from published Chroma records."""
    groups = {}

    def documents():
        for passage in passages:
            if passage.text is None:
                raise ValueError(f"Published passage {passage.id} has no text for BM25.")
            groups[passage.id] = passage.source
            yield passage.id, passage.text

    return BM25(documents()), groups
