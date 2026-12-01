# RAGEval file structure

RAGEval benchmarks retrieval and cited answer generation on TechQA. Run experiments through `scripts/` and build dense indexes with the modules in `src/rageval/ingestion/`. Installation and headline results are in the [README](Readme.md).

## Project layout

```text
RAGEval/
├── Readme.md                    # Setup and benchmark summary
├── FILE_STRUCTURE.md            # Repository and workflow guide
├── PLAN.md                      # Research milestones
├── pyproject.toml               # Python package and dense-model dependencies
├── requirement.txt              # EDA notebook dependencies
├── analysis.txt                 # Scratch snippet for inspecting a draft case
├── docs/
│   └── TechQA_Retrieval_Experiments.md
├── notebooks/
│   └── 01_techqa_eda.ipynb
├── datasets/
│   └── techqa/
│       ├── corpus/              # Downloaded source documents
│       ├── train.json           # TechQA labels for TRAIN and DEV
│       ├── rag_pilot.json       # Three answer and abstention pilot cases
│       └── rag_eval_24_draft.json # Cases used for the 24-case manual baseline
├── models/                      # Local BGE and Qwen embedding models
│   ├── bge-small-en-v1.5/
│   └── Qwen3-Embedding-0.6B/
├── indexes/                     # Saved dense indexes and Qwen checkpoints
│   ├── techqa_bge_small_512.npz
│   └── techqa_qwen3_embedding_06b.npz
├── reports/                     # Retrieval JSON files and generation runs
│   ├── gemini/
│   │   └── TechQA_Gemini_Baseline_24.md
│   └── ollama/
├── scripts/
│   ├── demos/
│   │   ├── demo_dense.py        # Inspect embeddings and document token lengths
│   │   └── search_dense.py      # Inspect BGE matches for one query
│   └── evaluation/
│       ├── evaluate_bm25.py
│       ├── evaluate_dense.py
│       ├── evaluate_qwen.py
│       ├── evaluate_chroma.py
│       ├── evaluate_hybrid.py
│       ├── evaluate_dense_hybrid.py
│       ├── evaluate_passage_retrieval.py
│       ├── evaluate_reranker.py
│       ├── build_rag_prompt.py
│       ├── evaluate_gemini.py
│       ├── evaluate_ollama.py
│       └── run_rag_pilot.py     # Shared runner called by both provider scripts
├── src/rageval/
│   ├── ingestion/
│   │   ├── build_chroma_index.py # Import saved Qwen vectors into local ChromaDB
│   │   ├── build_dense_index.py # Build BGE passages or the NumPy benchmark
│   │   ├── build_qwen_index.py  # Build Qwen passages or the NumPy benchmark
│   │   ├── chroma_store.py     # Publish a verified Chroma collection
│   │   ├── corpus.py           # Ordered corpus reads and fingerprints
│   │   ├── streaming.py        # Yield bounded file batches on demand in index order
│   │   ├── cleaning.py         # Normalize line endings and remove leading byte-order marks
│   │   ├── passages.py         # Shared text-preserving passages and legacy BM25 windows
│   │   └── indexing.py         # Direct passage indexing and legacy dense snapshots
│   ├── retrieval/
│   │   ├── bm25.py             # Lexical ranking and grouping by source file
│   │   ├── chroma.py           # Chroma retrieval grouped by source file
│   │   ├── dense.py            # Rank document vectors against query vectors
│   │   ├── fusion.py           # Reciprocal rank fusion (RRF)
│   │   ├── pipeline.py         # Turn a question into ranked source excerpts
│   │   └── reranking.py        # Score candidate documents or their passages
│   ├── generation/
│   │   ├── prompt.py           # Format questions and sources for cited answers
│   │   ├── gemini.py           # Gemini API client
│   │   ├── ollama.py           # Local Ollama client
│   │   └── http.py             # Shared JSON HTTP requests
│   ├── evaluation/
│   │   ├── techqa.py           # Split and duplicate audit, saved rankings
│   │   ├── rag.py              # Per-case metadata, errors and citation checks
│   │   └── reports.py          # JSON and JSONL generation reports
│   ├── serving/
│   │   └── api.py              # FastAPI endpoints for cited TechQA answers
│   ├── files.py                # Atomic file writes
│   └── tokenization.py         # Shared lexical word pattern
└── tests/
    ├── test_ingestion.py
    ├── test_retrievel.py
    └── test_rag_eval.py
```

The [local serving API](Readme.md#serve-techqa-locally) answers TechQA questions with ChromaDB and Ollama. `configs/`, `datasets/epics/`, and `.github/workflows/` are empty placeholders. The accelerator benchmark and CI evaluation are tracked in the [project plan](PLAN.md).

## Retrieval benchmarks

The corpus reader sorts paths so document vectors and filenames stay aligned. The BM25 benchmark records corpus and label fingerprints. Its primary Recall@5 score uses 141 unique answerable DEV questions after the split and duplicate audit. The report also gives Recall@5 across all answerable DEV records. The passage BM25 variant uses 256-token windows with 64 tokens of overlap and groups matches by source filename so the benchmark scores documents.

Run these from the project root after [setup](Readme.md#setup). Use `python -m` for the index builders and run the benchmark scripts from `scripts/evaluation/`. Use the saved reports and indexes when they match the inputs.

| Task | Module or script | Inputs and output |
| --- | --- | --- |
| Benchmark whole-document BM25 | `scripts/evaluation/evaluate_bm25.py` | Reads TechQA labels and corpus and writes [techqa_bm25.json](reports/techqa_bm25.json). |
| Build Chroma passage indexes | `rageval.ingestion.build_qwen_index` or `rageval.ingestion.build_dense_index` | Writes passage text and embeddings into a separate Chroma collection for each model. |
| Regenerate the NumPy benchmarks | Same builders with `--numpy` | Writes the historical whole-document NumPy snapshot for the selected model. |
| Benchmark BGE | `scripts/evaluation/evaluate_dense.py` | Reads the BM25 report, local BGE weights and BGE index and writes [techqa_dense_bge_small.json](reports/techqa_dense_bge_small.json). |
| Benchmark Qwen | `scripts/evaluation/evaluate_qwen.py` | Loads the saved Qwen index, replays the BGE rankings, and encodes Qwen queries. Writes [techqa_dense_qwen3_embedding_06b.json](reports/techqa_dense_qwen3_embedding_06b.json). |
| Fuse BM25 and Qwen rankings | `scripts/evaluation/evaluate_hybrid.py` | Rebuilds BM25 and ranks queries with the saved Qwen index. Writes candidates and fused rankings to [techqa_hybrid_bm25_qwen.json](reports/techqa_hybrid_bm25_qwen.json). |
| Fuse BGE and Qwen rankings | `scripts/evaluation/evaluate_dense_hybrid.py` | Reuses saved Qwen candidates and ranks queries with the BGE index. Writes [techqa_hybrid_bge_qwen.json](reports/techqa_hybrid_bge_qwen.json). |
| Fuse passage BM25 and Qwen rankings | `scripts/evaluation/evaluate_passage_retrieval.py` | Builds a passage BM25 index and reuses saved Qwen candidates. Writes [techqa_hybrid_bm25_passages_qwen.json](reports/techqa_hybrid_bm25_passages_qwen.json). |
| Compare MiniLM reranking | `scripts/evaluation/evaluate_reranker.py` | Reranks the saved BM25 + Qwen pool. Run whole-document scoring first to produce [techqa_reranker_minilm.json](reports/techqa_reranker_minilm.json), then add `--passages` to produce [techqa_reranker_minilm_passages.json](reports/techqa_reranker_minilm_passages.json). |

The downloaded corpus and model weights, generated indexes and checkpoints, and raw run traces are local artifacts. Model settings, benchmark commands, and per-method results are in the [retrieval experiment log](docs/TechQA_Retrieval_Experiments.md).

## Cited answer generation

The generation scripts read question text from `reports/techqa_bm25.json` and replay the saved top-five file rankings in `reports/techqa_hybrid_bm25_qwen.json`. They load those files from the corpus and format them in rank order with filename-based citation instructions. The case manifest can exclude a source for a controlled comparison.

`evaluate_gemini.py` uses `GEMINI_API_KEY` or reads the key from `~/.config/rageval/gemini_api_key`. `evaluate_ollama.py` uses the configured Qwen model on the local Ollama server. Both scripts default to `rag_pilot.json`, accept `--manifest` and `--case`, and write timestamped JSON under `reports/gemini/` or `reports/ollama/`. Use `--output` with a new `.jsonl` path for line-delimited output.

The runner records responses, token counts, prompt hashes, and citations that reference files outside the prompt. Human review scores answer correctness, citation support, and expected answer or abstention behavior. See the case-by-case [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md).

## Quick local checks

From the project root, run the offline suite, inspect BM25 matches for one question, and preview the prompt using saved rankings.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/evaluation/evaluate_bm25.py --question-id DEV_Q043
.venv/bin/python scripts/evaluation/build_rag_prompt.py DEV_Q043
```
