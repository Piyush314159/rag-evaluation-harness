# RAGEval file structure

The [project instructions](AGENTS.md) point to the [problem log skill](.agents/skills/rageval-problem-log/SKILL.md). The [project problem log](docs/Problems_and_Solutions.md) records diagnoses, fixes, and verification.

The Fujitsu agent searches B1 documents, reads B4 case records and combines both tools in a LangGraph workflow. [Run the agent](STARTUP.md) · [Evaluation commands](Readme.md) · [Progress and results](PROGRESS.md)

## Fujitsu layout

```text
RAGEval/
├── agent.md                              # Fujitsu pipeline diagrams
├── PROGRESS.md                           # Phase status and verified results
├── configs/fujitsu/
│   ├── phase3_demos.json                 # Combined question, policy passage, and inventory scenario
│   └── b4/
│       ├── fixtures.jsonl                # Starting records for all mock sessions
│       ├── tool_contracts.json           # Tool actions and argument schemas
│       └── pilot_manifest.json          # Read-only inventory pilot and expected matches
├── datasets/fujitsu/                     # Local source data and generated SQLite
│   ├── data/external_augmented/core/
│   │   ├── B1_augmented_raguard.jsonl    # Claims, candidate IDs, and benchmark labels
│   │   └── B4_augmented_toolemu.jsonl    # Requests and grading rubrics
│   ├── raguard/documents.csv              # RAGuard document text and metadata
│   └── b4/mock.sqlite3                   # Seeded B4 database
├── src/agent/
│   ├── shared/                          # Chroma, BM25, fusion, reranking, HTTP and file writes
│   ├── api.py                            # FastAPI app and demo context setup
│   ├── workflow/
│   │   ├── __init__.py                   # Shared workflow package
│   │   ├── codex.py                      # Signed-in Codex CLI and structured output validation
│   │   ├── graph.py                      # Tool execution, SKU follow-up, and citation checks
│   │   ├── router.py                     # Structured Codex routing
│   │   ├── response_writer.py            # Cited Codex reply from retrieved evidence
│   │   └── schemas.py                    # ToolCall and AgentResponse
│   ├── evaluation/
│   │   ├── case_cli.py                   # Answer or review a single case with Codex
│   │   ├── grounding.py                 # Evidence review and checked answer replay
│   │   └── expanded_b4.py               # Codex action decisions and local SQLite checks
│   ├── b1/
│   │   ├── cases.py                      # Load one claim and its candidate IDs
│   │   ├── ingestion.py                  # Load the CSV and split documents into passages
│   │   ├── embeddings.py                 # Local Ollama passage and query embeddings
│   │   ├── retrieval.py                  # Query saved Chroma passages for one case
│   │   ├── ollama_startup.py             # Readiness check and on-demand macOS startup
│   │   └── tools.py                      # Case-scoped search_documents tool
│   ├── b4/
│   │   ├── cases.py                      # Load B4 cases by source ID
│   │   ├── seed.py                       # Validate fixtures and populate SQLite
│   │   ├── inventory.py                  # Read-only inventory lookup
│   │   └── mock_tools.py                 # Case-scoped sessions, mock actions, and traces
│   ├── b4_mock.py                        # Compatibility imports for mock sessions
│   └── inventory.py                      # Compatibility import for inventory lookup
├── scripts/fujitsu/
│   ├── build_b4_sqlite.py                 # Build the B4 SQLite database
│   ├── build_b1_index.py                  # Split and build the Nomic Chroma collection
│   ├── build_b1_minilm_index.py           # Build a MiniLM or Qwen collection from saved passages
│   ├── benchmark_b1_nomic.py              # Time 500 passages with Nomic, MiniLM, or Qwen
│   ├── evaluate_b1_retrieval.py            # Score standalone and hybrid B1 retrieval
│   ├── build_phase3_demo.py               # Build and check the synthetic policy collection
│   └── smoke_agent_graph.py               # Verify the three Phase 3 lookup paths
├── indexes/fujitsu/                      # Generated local files
│   ├── b1/
│   │   ├── chroma/                       # Full Nomic, MiniLM, and Qwen vector collections
│   │   ├── pilot_chroma/                 # Small development collection
│   │   ├── manifest.json                 # Full Nomic collection and build settings
│   │   ├── minilm_manifest.json          # Full MiniLM collection and build settings
│   │   └── qwen_manifest.json            # Full Qwen collection and build settings
│   └── phase3_demo/chroma/                # Nomic collection for the synthetic policy
├── reports/fujitsu/b1/
│   ├── nomic_retrieval.json
│   ├── minilm_retrieval.json
│   ├── qwen_retrieval.json
│   ├── bm25_retrieval.json
│   ├── bm25_nomic_rrf.json
│   ├── bm25_nomic_rerank.json
│   ├── nomic_qwen_rrf.json
│   └── nomic_qwen_rerank.json
└── tests/                               # B4, workflow, API and retrieval checks
```

The B1 builders share the Chroma helpers in [chroma_store.py](src/agent/shared/chroma_store.py). Each dense model has its own collection and manifest, with identical passage IDs and text across the three benchmark collections. The B1 evaluator applies the case's candidate IDs and writes a per-case report. [B1 commands](Readme.md#fujitsu-b1-retrieval)

The API and smoke script import the same `agent.workflow` modules. Run FastAPI as `agent.api:app` and use `scripts/fujitsu/` for the commands that build or check the demo. [Fujitsu demo commands](Readme.md#serve-the-fujitsu-agent-locally)

### Layout for later phases

Reuse the existing evaluation and chat modules. The answer cache is separate from the benchmark data.

| Responsibility | Existing or planned location |
|---|---|
| Phase 4 case execution, scoring, and LangSmith integration | `src/agent/evaluation/` |
| Phase 4 runtime scope and evidence policies | `src/agent/guardrails/` |
| Case manifests and expected outcomes | `configs/fujitsu/evaluation/` |
| Evaluation command | `scripts/fujitsu/evaluate_agent.py` |
| Per-run evaluation summaries | `reports/fujitsu/evaluation/` |
| Phase 5 plain-English case questions | `src/agent/chat.html`, `src/agent/api.py` and `src/agent/workflow/` |
| Phase 5 uncached evaluation | `src/agent/evaluation/grounding.py` and `reports/fujitsu/phase5/` |
| Phase 6 cache implementation and comparison results | `src/agent/cache.py`, `indexes/fujitsu/answers.sqlite3` and `reports/fujitsu/cache/` |

Place unit tests in `tests/` beside the existing tests and save generated databases and indexes under the Git-ignored `datasets/` and `indexes/` roots. [Evaluation plan](PLAN.md#4-evaluate-routing-answers-and-guardrails)

## Local checks

Run `.venv/bin/python -m unittest discover -s tests -v` for the offline suite. With the local stores, Ollama and Codex ready, run `.venv/bin/python scripts/fujitsu/smoke_agent_graph.py` to verify citations, inventory clarification and the combined policy lookup.
