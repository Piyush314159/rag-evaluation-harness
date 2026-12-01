# RAGEval

RAGEval evaluates retrieval and cited answer generation for technical support questions. The current benchmark uses TechQA. The planned application is a cited assistant for SuperKEKB, Belle II, and EPICS documentation, followed by a simulation study of injection recovery after an interruption.

## TechQA results

| Retrieval method        | Labeled source in top five | Recall@5 |
| ----------------------- | -------------------------: | -------: |
| BM25                    |                     91/141 |   64.54% |
| BGE Small               |                     91/141 |   64.54% |
| Qwen, CPU query replay  |                    102/141 |   72.34% |
| BM25 + Qwen rank fusion |                    102/141 |   72.34% |

Recall@5 counts how often the labeled TechQA source file appears among the first five results. Qwen and BM25 + Qwen tied in the same run and found the labeled source for different questions.

In a separate manual review, Gemini met the expected answer or abstention behavior on **19 of 24 cases**. See the [retrieval experiments](docs/TechQA_Retrieval_Experiments.md) and [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md) for the protocols and individual results.

## Setup

From the project root, create a Python 3.11 environment and install the package with its dense-model dependencies:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dense]'
```

For the EDA notebook, also run `.venv/bin/python -m pip install -r requirement.txt`.

To run the TechQA benchmarks, download `train.json` and `corpus.zip` from [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/tree/main). Put `train.json` in `datasets/techqa/` and extract the documents into `datasets/techqa/corpus/`.

For dense retrieval, download [BGE Small](https://huggingface.co/BAAI/bge-small-en-v1.5) to `models/bge-small-en-v1.5/` and the [pinned Qwen3 Embedding revision](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) to `models/Qwen3-Embedding-0.6B/`. Build the indexes using the commands below.

## Run locally

Run the offline tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Inspect BM25 results for one labeled question:

```bash
.venv/bin/python scripts/evaluation/evaluate_bm25.py --question-id DEV_Q043
```

Preview the prompt for the same question using the saved hybrid rankings:

```bash
.venv/bin/python scripts/evaluation/build_rag_prompt.py DEV_Q043
```

The BM25 command uses `datasets/techqa/train.json` and `datasets/techqa/corpus/`. The prompt command also reads the saved BM25 and hybrid reports. Dense benchmarks use model files in `models/` and document indexes in `indexes/`.

To regenerate the historical whole-document NumPy benchmarks, run the command for the embedding model.

```bash
.venv/bin/python -m rageval.ingestion.build_dense_index --numpy  # BGE Small
.venv/bin/python -m rageval.ingestion.build_qwen_index --numpy   # Qwen3 Embedding
```

The BGE and Qwen evaluators read the saved indexes and encode the benchmark questions. Qwen indexing accepts `--device` and `--batch-size` for document encoding. The same flags on the Qwen evaluator control query encoding.

### Build passage indexes in local ChromaDB

Install the dense and Chroma dependencies. Build the Qwen passage collection for the API. The BGE option builds a separate collection from the same passage boundaries.

```bash
.venv/bin/python -m pip install -e '.[dense,chroma]'
.venv/bin/python -m rageval.ingestion.build_qwen_index
.venv/bin/python -m rageval.ingestion.build_dense_index  # Optional BGE collection
```

The builders read and clean the corpus, split it into overlapping passages of up to 1,200 characters, and write embeddings, passage text, and source metadata directly to Chroma. The active collection is recorded in the corresponding `indexes/chroma/techqa-*-passages-current.json` manifest after the build finishes. Rerunning a partial build with the same inputs reuses passage records already stored.

You can import the historical whole-document Qwen snapshot with `.venv/bin/python -m rageval.ingestion.build_chroma_index`. To compare it with exact NumPy retrieval, run `.venv/bin/python scripts/evaluation/evaluate_chroma.py`. Add `--passages` after building the Qwen passage collection to measure passage retrieval, grouped by source document, on the same benchmark questions.

## Serve TechQA locally

Install the serving, dense, and Chroma dependencies. By default the API opens the Qwen passage collection. If only the imported whole-document Chroma collection is available, the default retriever uses that collection.

```bash
.venv/bin/python -m pip install -e '.[dense,serving]'
```

Start Ollama with the `qwen3.5:4b-q4_K_M` model available locally. Set `RAGEVAL_OLLAMA_MODEL` to use a different installed model. From the project root, start the API.

```bash
.venv/bin/python -m uvicorn rageval.serving.api:app --host 127.0.0.1 --port 8000
```

Try `POST /ask` in the [interactive API docs](http://127.0.0.1:8000/docs) or send a request from the terminal.

```bash
curl -sS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Where can I download IBM Tivoli Network Manager IP Edition version 4.2.0.1?"}'
```

Set `RAGEVAL_RETRIEVER=bge` to serve the BGE passage collection. `bm25` builds an in-memory keyword index over an available passage collection at startup. `hybrid` uses the Qwen passage collection and combines keyword ranks with Qwen similarity ranks. The API returns up to five distinct sources with cited passages and limits the answer to 160 tokens for local generation. `GET /health` reports the retrieval mode and configured generator.

See [project structure](FILE_STRUCTURE.md) for the file layout and [the project plan](PLAN.md) for the accelerator research milestones.
