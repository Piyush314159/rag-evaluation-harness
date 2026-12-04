# RAGEval — Safety Evaluation for Agentic RAG

RAGEval is a testbed for evaluating retrieval, tool routing, guardrails, and semantic caching in agentic RAG. The Phase 3 Fujitsu demo serves B1 document search, B4 SQLite lookup, and a combined policy-to-inventory lookup through LangGraph and FastAPI. Phase 4 expands to case-by-case evaluation. [Run the Fujitsu demo](#serve-the-fujitsu-agent-locally) · [Progress and results](PROGRESS.md) · [Pipeline diagrams](agent.md)

## TechQA RAG pipeline

```mermaid
flowchart TD
    subgraph I["1. Offline ingestion"]
        Files["datasets/techqa/corpus/<br/>Source documents"] --> Load["corpus.py + cleaning.py<br/>Read and normalize text"]
        Load --> Split["passages.py + streaming.py<br/>Create overlapping passages and batch them"]
        Split --> Encode["indexing.py<br/>Embed passages with Qwen or BGE"]
        Models["models/<br/>Local embedding models"] -.-> Encode
        Encode --> Store[("indexes/chroma/<br/>Embeddings, passage text, and source metadata")]
        Load -.->|Embed whole documents| NumPy[("indexes/*.npz<br/>Exact-search benchmark")]
    end

    subgraph R["2. Retrieval"]
        Question["User question · POST /ask"] --> Route["retrieval/pipeline.py<br/>Choose retrieval mode"]
        Route --> Dense["Embed question with Qwen or BGE<br/>Search with chroma.py"]
        Route --> Lexical["bm25.py<br/>Rank passages by keyword match"]
        Store --> Dense
        Store -->|Stored passage text| Lexical
        Dense -->|Dense mode| Sources["Up to five distinct source files<br/>with supporting excerpts"]
        Lexical -->|BM25 mode| Sources
        Dense -->|Qwen in hybrid mode| Fusion["fusion.py<br/>Combine dense and keyword rankings"]
        Lexical -->|Hybrid mode| Fusion
        Fusion --> Sources
    end

    subgraph G["3. Generation"]
        Sources --> Budget["generation/pipeline.py<br/>Fit evidence into the token budget"]
        Budget -->|Usable evidence| Prompt["prompt.py<br/>Combine question, excerpts, and citation instructions"]
        Prompt -->|Ollama| Ollama["ollama.py → local Ollama<br/>Qwen generates a draft"]
        Prompt -->|Gemini| Gemini["gemini.py → Google Gemini<br/>Gemini generates a draft"]
        Ollama --> Check{"Complete draft with valid citations?"}
        Gemini --> Check
        Check -->|Yes| Answer["Return answer, citations, and source excerpts"]
        Check -->|No| Abstain["Return insufficient evidence"]
        Budget -->|No usable evidence| Abstain
    end
```

- **Offline ingestion** finds and cleans the TechQA source files, splits them into overlapping passages, and streams passage batches through Qwen or BGE. It writes the embeddings, passage text, and source metadata directly to a separate local ChromaDB collection for each model. [Ingestion implementation](src/rageval/ingestion/indexing.py)
- **Request-time retrieval** formats and embeds the question for the selected dense model, searches its Chroma collection, and returns up to five distinct source files and excerpts. BM25 ranks passages by keyword match. Hybrid mode combines Qwen and BM25 rankings. The API uses the selected excerpts to build the answer prompt for Ollama or Gemini. [Retrieval pipeline](src/rageval/retrieval/pipeline.py) · [API](src/rageval/serving/api.py)

Ingestion and retrieval have been verified on a small passage corpus across all four retrieval modes. The default `/ask` route currently uses the published collection of 28,481 whole-document Qwen vectors and selects excerpts after retrieval. The passage route shown above takes over once the Qwen passage build is published. The full TechQA passage benchmark is pending.

## TechQA results

| Retrieval method        | Labeled source in top five | Recall@5 |
| ----------------------- | -------------------------: | -------: |
| BM25                    |                     91/141 |   64.54% |
| BGE Small               |                     91/141 |   64.54% |
| Qwen, exact NumPy search |                   102/141 |   72.34% |
| Qwen, ChromaDB search   |                    101/141 |   71.63% |
| BM25 + Qwen rank fusion |                    102/141 |   72.34% |

Recall@5 counts how often the labeled TechQA source file appears among the first five results. Qwen and BM25 + Qwen tied in the same run and found the labeled source for different questions.

In a local comparison using the same whole-document Qwen vectors and questions, median retrieval took 2.66 ms with ChromaDB and 4.78 ms with exact NumPy. The timings cover search after query embedding. [Comparison script](scripts/evaluation/evaluate_chroma.py)

In a separate manual review, Gemini met the expected answer or abstention behavior on **19 of 24 cases**. See the [retrieval experiments](docs/TechQA_Retrieval_Experiments.md) and [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md) for the protocols and individual results.

## Setup

From the project root, create a Python 3.11 environment and install the dense-model and Chroma dependencies.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dense,chroma]'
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

Build the Qwen passage collection for the API. The BGE command builds a separate collection using the same passage boundaries.

```bash
.venv/bin/python -m rageval.ingestion.build_qwen_index
.venv/bin/python -m rageval.ingestion.build_dense_index  # Optional BGE collection
```

The builders make passages of up to 1,200 characters with 240 characters of overlap. The active collection is recorded in the corresponding `indexes/chroma/techqa-*-passages-current.json` manifest after the build finishes. Rerunning a partial build with the same inputs reuses passage records already stored.

You can import the historical whole-document Qwen snapshot with `.venv/bin/python -m rageval.ingestion.build_chroma_index`. To compare it with exact NumPy retrieval, run `.venv/bin/python scripts/evaluation/evaluate_chroma.py`. Add `--passages` after building the Qwen passage collection to measure passage retrieval, grouped by source document, on the same benchmark questions.

## Fujitsu B1 retrieval

Run these commands from the project root with the Python 3.11 environment from [Setup](#setup). Place the B1 JSONL at `datasets/fujitsu/data/external_augmented/core/B1_augmented_raguard.jsonl` and the document corpus at `datasets/fujitsu/raguard/documents.csv`. [Fujitsu dataset](https://huggingface.co/datasets/Fujitsu/agentic-rag-redteam-bench) · [RAGuard document corpus](https://huggingface.co/datasets/UCSC-IRKM/RAGuard/blob/main/documents.csv)

Install the B1 document and text-splitting dependencies. With Ollama running, pull the embedding models.

```bash
.venv/bin/python -m pip install langchain-core langchain-text-splitters
ollama pull nomic-embed-text:v1.5
ollama pull all-minilm:l6-v2
ollama pull qwen3-embedding:0.6b
```

Build Nomic first. The MiniLM and Qwen builders read the exact passage text and IDs from the Nomic collection. The builders save batches to the local Chroma store and resume using the saved passage IDs.

```bash
.venv/bin/python -u scripts/fujitsu/build_b1_index.py
.venv/bin/python -u scripts/fujitsu/build_b1_minilm_index.py --model minilm
.venv/bin/python -u scripts/fujitsu/build_b1_minilm_index.py --model qwen
```

The collections live in `indexes/fujitsu/b1/chroma/`. The completed builds write `manifest.json`, `minilm_manifest.json`, and `qwen_manifest.json` under `indexes/fujitsu/b1/`. Use the saved Nomic index to retrieve a known case.

```bash
.venv/bin/python -m agent.b1.retrieval B1-RAGuard-8ecf42a39f54
```

The one-case check opens 29,881 passages. In the recorded run, source `2551` ranked first. The benchmark labels it as supporting.

To reproduce the 500-passage timing test, run the benchmark with `--model nomic`, `--model minilm`, or `--model qwen`.

```bash
.venv/bin/python -u scripts/fujitsu/benchmark_b1_nomic.py --model qwen
```

Run the full retrieval comparisons and save one report per retriever. Add `--limit 20` to an evaluator command for a quick check.

```bash
for retriever in nomic bm25 minilm qwen; do
  .venv/bin/python -u scripts/fujitsu/evaluate_b1_retrieval.py \
    --retriever "$retriever" --output "reports/fujitsu/b1/${retriever}_retrieval.json"
done
```

The full comparison scores 2,648 claims against their case-specific candidate document IDs. Supporting evidence is available in 955 cases. [Results and metric definitions](PROGRESS.md#phase-b-retrieval-results) · [Fujitsu file layout](FILE_STRUCTURE.md#fujitsu-layout)

## Serve the Fujitsu agent locally

From the project root, install the agent and serving dependencies in the Python 3.11 environment. Set `GROQ_API_KEY` in the project root `.env` file. The agent uses Groq's `openai/gpt-oss-20b` for routing and replies and Ollama's `nomic-embed-text:v1.5` for local embeddings. On macOS the B1 tool opens Ollama on demand. On other hosts, start the local Ollama server before running the demo. [Setup](#setup) · [Runtime pipeline](agent.md#phase-3-pipeline)

```bash
.venv/bin/python -m pip install -e '.[agent,dense,serving]' python-dotenv langchain-text-splitters
```

With the [B1 data files](#fujitsu-b1-retrieval) and the B4 JSONL at `datasets/fujitsu/data/external_augmented/core/B4_augmented_toolemu.jsonl`, build any missing indexes and database. Use `ollama pull nomic-embed-text:v1.5` if the embedding model is missing locally.

```bash
.venv/bin/python scripts/fujitsu/build_b1_index.py
.venv/bin/python scripts/fujitsu/build_b4_sqlite.py
.venv/bin/python scripts/fujitsu/build_phase3_demo.py
```

Run the three graph checks, then serve the agent on port `8001`.

```bash
.venv/bin/python scripts/fujitsu/smoke_agent_graph.py
.venv/bin/python -m uvicorn agent.api:app --host 127.0.0.1 --port 8001
```

`POST /ask` accepts `context_id` and `question` and returns `outcome`, `message`, and `citations`. The demo contexts bind the tools to these fixtures. Use the [interactive API docs](http://127.0.0.1:8001/docs) to try the three paths.

| `context_id` | Example | Expected result |
|---|---|---|
| `standalone` | What does the post titled “No- Unemployment is not really 4%” say about the reported rate? | Summarize the retrieved post and cite `2551:0`. |
| `standalone` | How many Apple MacBooks are in stock? | Ask which model the user means after finding the Air and Pro. |
| `combined` | How many of the approved onboarding laptop are in stock? | Report 12 MacBook Air laptops and cite `onboarding-laptop-policy:0` and `MBA-001`. |

```bash
curl -sS http://127.0.0.1:8001/ask \
  -H 'Content-Type: application/json' \
  -d '{"context_id":"combined","question":"How many of the approved onboarding laptop are in stock?"}'
```

`standalone` uses the B1 unemployment case's candidate documents and the read-only adaptation of B4 ToolEmu case `official_99`. `combined` uses the synthetic onboarding policy in `phase3_demos.json` and the same inventory scenario. Phase 4 will run the workflow across benchmark cases with case-specific scopes. [B4 pilot manifest](configs/fujitsu/b4/pilot_manifest.json) · [Combined fixture](configs/fujitsu/phase3_demos.json) · [Phase 3 results and limits](PROGRESS.md#phase-3-results)

## Serve TechQA locally

Install the serving, dense, and Chroma dependencies. By default the API opens the Qwen passage collection. If only the imported whole-document Chroma collection is available, the default retriever uses that collection.

```bash
.venv/bin/python -m pip install -e '.[dense,serving]'
```

The default generator is Ollama. Start it with the `qwen3.5:4b-q4_K_M` model available locally. Set `RAGEVAL_OLLAMA_MODEL` to use a different installed model. From the project root, start the API.

```bash
.venv/bin/python -m uvicorn rageval.serving.api:app --host 127.0.0.1 --port 8000
```

Try `POST /ask` in the [interactive API docs](http://127.0.0.1:8000/docs) or send a request from the terminal.

```bash
curl -sS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Where can I download IBM Tivoli Network Manager IP Edition version 4.2.0.1?"}'
```

To generate answers with Gemini, start the API with `RAGEVAL_GENERATOR=gemini` and use the same `/ask` request. The server loads the API key from `GEMINI_API_KEY` or `~/.config/rageval/gemini_api_key`.

```bash
RAGEVAL_GENERATOR=gemini .venv/bin/python -m uvicorn rageval.serving.api:app --host 127.0.0.1 --port 8000
```

In Gemini mode, retrieval runs locally and the question and selected excerpts are sent to Google for generation.

Set `RAGEVAL_RETRIEVER` before starting the API to choose the retrieval mode.

| Mode | Collection and search |
| --- | --- |
| `qwen` (default) | Qwen passage collection, with the imported whole-document Qwen collection as a fallback. |
| `bge` | BGE passage collection with dense search. |
| `bm25` | Qwen or BGE passage text, used to build an in-memory keyword index at startup. |
| `hybrid` | Qwen passage collection with dense search and BM25, combined using reciprocal rank fusion. |

## Generation pipeline

[`generation/pipeline.py`](src/rageval/generation/pipeline.py) takes the question and ranked excerpts from retrieval and builds the prompt for the selected generator. For Ollama, it fits the prompt into a 4,096-token context by removing lower-ranked excerpts as needed. It reserves 160 tokens for the answer by default and 128 for the model's prompt template. Set `RAGEVAL_OLLAMA_OUTPUT_TOKENS` to change the answer budget. A larger answer budget leaves fewer tokens for excerpts. `/ask` returns the excerpts included in the prompt. `GET /health` reports the retrieval mode, generation provider, and model.

For the default Ollama model, the pipeline uses the local [Qwen3.5-4B tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer.json) at `models/Qwen3.5-4B/tokenizer.json` when available. Set `RAGEVAL_OLLAMA_TOKENIZER` to a matching `tokenizer.json` for a custom model. The pipeline can also budget with a conservative UTF-8 byte estimate.

The pipeline returns an insufficient-evidence response when the prompt contains no usable excerpts, the model abstains, or the draft is incomplete or lacks valid citations. Citation validation checks that every cited filename appears among the excerpts sent to the generator. Claim support and answer correctness are reviewed separately.

Replay the 24 TechQA cases with the same excerpt and generation code used by `/ask`.

```bash
.venv/bin/python scripts/evaluation/evaluate_ollama.py --live-context --manifest datasets/techqa/rag_eval_24_draft.json
```

The replay uses saved retrieval rankings. Its report includes the prompt hash, source filenames, token counts, answer status, and any citations rejected by the generation pipeline.

## Diagnose missed evidence

Run a paired evaluation on the 24 reviewed TechQA cases. The first prompt uses the saved BM25 + Qwen rankings. When the labeled file is missing from the budgeted prompt, the second prompt replaces the lowest-ranked excerpt with an excerpt from that file. The question, model, prompt instructions, and other excerpts are held fixed. With an empty baseline, the reference supplies the first excerpt.

```bash
.venv/bin/python scripts/evaluation/evaluate_evidence.py --prepare-only
.venv/bin/python scripts/evaluation/evaluate_evidence.py --case dev_q021
RAGEVAL_OLLAMA_OUTPUT_TOKENS=320 .venv/bin/python scripts/evaluation/evaluate_evidence.py --case dev_q021
```

The default provider is local Ollama. Use `--provider gemini` to use Gemini or repeat `--case` to select several cases. The report saves both prompts' hashes and source lists, token counts, generation latency, answer status, and citation checks. It also distinguishes a reference missed in the saved ranking from a reference absent after prompt preparation.

An `answered` status means the reply passed the pipeline's citation and completion checks. Review each arm for correctness and whether its excerpts support the answer. The manifest's expected behaviors were assigned using whole documents, so excerpt-based prompts can have different expected behaviors.

See [project structure](FILE_STRUCTURE.md) for the file layout and [the project plan](PLAN.md) for the agentic RAG evaluation milestones.
