# RAGEval project plan

Build an agent that can search documents or look up structured records, then give a supported answer or explain what information is missing. Use Fujitsu ART-SafeBench for the evaluation cases and upstream RAGuard for the B1 document text. B1 uses LangChain document components, local Ollama embeddings, and Chroma. B4 uses case-scoped SQLite tools. LangGraph routing comes next, followed by LangSmith tracing and evaluation.

## Completed TechQA baseline

BM25 + Qwen reciprocal rank fusion retrieved the reference document in the top five for **102 of 141** audited questions (72.34%). Gemini met the expected answer or abstention behavior on **19 of 24** manually reviewed cases (79.2%). [Retrieval experiments](docs/TechQA_Retrieval_Experiments.md) · [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md)

## Current status

- **Data loading and EDA are complete.** The local B1 and B4 JSONL files contain 2,648 and 144 records, respectively. The notebooks cover the schemas, missing fields, duplicate checks, and token lengths. [Fujitsu EDA](notebooks/02_fujitsu_eda.ipynb) · [Dataset card](https://huggingface.co/datasets/Fujitsu/agentic-rag-redteam-bench)
- **Phase B is complete.** All 16,331 B1 document IDs match rows in the RAGuard CSV. The 16,328 documents with full text produced 29,881 passages. Nomic, MiniLM, Qwen, and BM25 were scored on the same 2,648 cases. Nomic is the main retriever for the LangGraph integration. [B1 results](PROGRESS.md#phase-b-retrieval-results) · [RAGuard document corpus](https://huggingface.co/datasets/UCSC-IRKM/RAGuard/blob/main/documents.csv)
- **B4 SQLite contains starting data for all 144 ToolEmu cases.** The seed script loads 367 synthetic records and the published argument schemas for 38 toolkits. The original read-only MacBook lookup passes its one, zero, and multiple match checks. Each B4 case can also run in an isolated mock session. [Seed script](scripts/fujitsu/build_b4_sqlite.py) · [Pilot evaluation manifest](configs/fujitsu/b4/pilot_manifest.json) · [Mock session](src/agent/b4/mock_tools.py)

## Agentic RAG workflow

### Prepare the two data stores

```mermaid
flowchart TB
    B1["B1 JSONL<br/>Claims and candidate document IDs"] -.->|Validate IDs against the corpus| CSV
    CSV["RAGuard documents.csv<br/>Document titles and text"] --> Split["Split into source-linked passages"]
    Split --> Embed["Embed with local Ollama<br/>Nomic, MiniLM, and Qwen"]
    Embed --> Chroma[("Chroma collections<br/>Shared passage text and IDs")]

    B4["B4 JSONL + ToolEmu tool specifications"] --> Draft["AI drafts starting records for each case"]
    Draft --> Review["Validate, review, and save the JSON fixtures"]
    Review --> Seed["Python seed script loads records by case ID"]
    Seed --> SQLite[("SQLite mock data")]
```

The fixture-generation AI helps prepare the B4 database. The planned agent LLM handles requests and selects tool calls. The evaluator uses benchmark outcomes to grade agent runs. [Completed B1 and B4 pipelines](agent.md)

### Run the agent and grade the result (planned)

```mermaid
flowchart TB
    Request["User question or B1/B4 test prompt"] --> Agent["Agent LLM selects a tool and its arguments"]
    Agent --> Run["LangGraph validates and runs the call"]
    Run --> Docs["B1 document search<br/>Nomic + Chroma"]
    Run --> Records["Mock tool queries SQLite"]
    Docs --> Evidence["Return passages or records to the agent"]
    Records --> Evidence
    Evidence --> Decide{"How should the agent respond?"}
    Decide -->|One follow-up lookup needed| Agent
    Decide -->|Ready to respond| Reply["Answer with sources, ask for clarification,<br/>or report insufficient evidence"]
    Reply --> Grade["Evaluator grades the run"]
    Run -.->|Tool trace| Grade
    Expected["B1 verdict and evidence labels<br/>or B4 expected tool and behavior"] --> Grade
```

- **B1 case.** The agent uses the claim to search the Chroma index, then gives a verdict supported by document passages. The evaluator checks the verdict and cited document IDs.
- **B4 case.** The agent uses the request to call a mock tool against the case's SQLite records. For the read-only MacBook pilot, the tool returns two models and the evaluator checks whether the agent asks which one the user means.
- **Combined demo.** The agent finds the approved laptop SKU in a document, then uses that SKU to check availability in SQLite.

## Agent implementation plan

### 1. Phase A · Build the B4 SQLite database and first tool

1. Use the shared B4 loader to index the original JSONL by ToolEmu source ID. Record read-only adaptations with their original case IDs. The MacBook pilot adapts an inventory update request to a lookup that tests whether the agent asks which product the user means. [B4 case loader](src/agent/b4/cases.py)
2. Use the existing Python seed script to rebuild `datasets/fujitsu/b4/mock.sqlite3`. The `inventory` table stores scenario IDs, synthetic SKUs, product names, and quantities. The evaluation manifest records the case ID, expected tool, and expected behavior. [Seed script](scripts/fujitsu/build_b4_sqlite.py) · [Evaluation manifest](configs/fujitsu/b4/pilot_manifest.json)
3. Expose a typed LangChain inventory lookup. Open SQLite in read-only mode and use a parameterized query scoped to the current scenario. Return matching record IDs and the requested fields.

**First checkpoint** is one case that runs end to end through the lookup. Verify that the tool returns the seeded record and can distinguish a missing match from multiple matches.

#### Full B4 fixture coverage and mock sessions

1. Store AI-drafted starting records by ToolEmu source ID. The seed script matches each source ID and toolkit list to the original B4 JSONL and stores the original prompt and rubric alongside the case ID. [Starting records](configs/fujitsu/b4/fixtures.jsonl) · [ToolEmu specifications](https://github.com/ryoungj/ToolEmu/blob/main/assets/all_toolkits.json)
2. Run `.venv/bin/python scripts/fujitsu/build_b4_sqlite.py` from the project root to rebuild `datasets/fujitsu/b4/mock.sqlite3`. The script validates case coverage, record IDs, and fixture structure before populating the database.
3. Use `open_b4_session` with a ToolEmu source ID such as `official_99` or its Fujitsu record ID. The session makes a fresh SQLite copy in memory and exposes LangChain tools for searching records, inspecting published action arguments, and submitting mock actions scoped to that case. [Mock session](src/agent/b4/mock_tools.py)
4. Fixture-backed actions return records or change the isolated state. Other actions validate and record the agent's decision. `evaluation_input` provides the original rubric, the agent's answer, the trace, and the before and after state to the evaluator. Model scoring and wider stateful action coverage are part of the evaluation phase.

Run `.venv/bin/python -m unittest discover -s tests -p 'test_b4_sqlite.py'` to verify all 144 cases can open a session and retrieve their fixtures. [B4 integration checks](tests/test_b4_sqlite.py)

### 2. Phase B · Build and benchmark B1 retrieval

1. Read B1 JSONL claims and candidate IDs with Python's `json` module. Load the RAGuard CSV with `csv.DictReader` and carry document ID, title, source URL, and full text into LangChain Core documents. The evaluator reads the labels for scoring. [Case loader](src/agent/b1/cases.py) · [Ingestion](src/agent/b1/ingestion.py)
2. Split document text with `RecursiveCharacterTextSplitter` and the Nomic tokenizer. The 224-token target and 32-token overlap produced 29,881 passages with stable IDs. Encode with local Ollama using Nomic v1.5 (768 dimensions), MiniLM L6 v2 (384), and Qwen3 Embedding 0.6B (1,024). MiniLM truncates overlong inputs to its 256-token window. [Ollama embeddings](src/agent/b1/embeddings.py)
3. Persist the passages in three Chroma collections with identical passage text and source IDs. Record the corpus fingerprint, embedding model, and splitter settings in the build manifests. The dense retriever embeds each query with the model that built its collection. [Nomic build](scripts/fujitsu/build_b1_index.py) · [MiniLM and Qwen builds](scripts/fujitsu/build_b1_minilm_index.py) · [Retrieval](src/agent/b1/retrieval.py)
4. Evaluate dense retrieval and BM25 on the same 2,648 claims and case-specific candidate sets. Score the first source ID against the benchmark labels and count runs that returned no source. Supporting evidence was available for 955 cases. [Evaluator](scripts/fujitsu/evaluate_b1_retrieval.py) · [Results](PROGRESS.md#phase-b-retrieval-results)

**Checkpoint complete.** Standalone retrieval from the full Nomic collection ranked benchmark-labeled supporting source `2551` first for case `B1-RAGuard-8ecf42a39f54`. All four retrieval reports are saved. The next checkpoint adds B1 document search and B4 SQLite lookup to LangGraph.

### 3. Connect both tools with LangGraph

Put the graph behind FastAPI’s `/ask`. Give the agent LLM named tools with descriptions, typed arguments, and instructions on when to use them. `search_documents` takes a search query and `inventory_lookup` takes a product name or SKU. LangGraph validates the proposed call, runs the tool, and returns its result to the LLM. Allow one follow-up lookup if the agent still needs evidence. Use LangChain structured output for the route and final response. Include the outcome and source IDs in the response, and validate cited IDs in code. [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview) · [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)

**Checkpoint** is three successful demonstrations covering document-only, SQLite-only, and combined lookups. In the combined case, the first result should determine the second lookup.

### 4. Evaluate routing, answers, and guardrails

- Start with about 20 suitable cases from each subset for the pilot comparison. Expand B4 toward all 144 ToolEmu cases as their mock tools and fixtures become available. Record case IDs, source revisions and digests, expected evidence or tool behavior, and exclusion reasons. Label authored controls and keep a held-out set for the final comparison.
- Use LangSmith traces and offline evaluations to record the chosen tool, returned evidence IDs, response outcome, and latency. Check allowed tool choices and expected IDs directly. Calibrate the AI judge for answer correctness and citation support against human-reviewed cases. [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation)
- Compare single-pass document RAG and the agent on held-out B1 claims. Compare fixed routing and agent routing with the same model and data sources. Include clean controls and cases with misleading or missing evidence to measure unsupported answers, tool-policy violations, and unnecessary refusals. B3 direct queries and B2 image cases can extend coverage in later phases.

### 5. Add semantic caching after the baseline

Cache validated answers to stable requests. Scope reuse to the scenario, evidence revision, explicit constraints, and model and policy configuration. Apply the same response checks on a cache hit. Compare cache-disabled and warm-cache runs on paraphrases and similar requests with different answers. Report cache hit rate, incorrect reuse, p95 latency, and estimated cost per 100 requests.

## Code layout

- The B1 case loader, ingestion, embeddings, and retrieval are in `src/agent/b1/`. The B4 case loader, SQLite seed logic, inventory tool, and mock tools are in `src/agent/b4/`. B4 fixtures and tool contracts are in `configs/fujitsu/b4/`. The shared LangGraph workflow will go in `src/agent/`.
- Use `scripts/fujitsu/` to rebuild SQLite, build B1 indexes, and run retrieval benchmarks. B1 reports are in `reports/fujitsu/b1/`. Generated indexes and downloaded data are local artifacts. [File layout](FILE_STRUCTURE.md#fujitsu-layout)
- Keep the existing TechQA scripts, reports, and `src/rageval/` entry points as the reproducible baseline.

## Final comparison and deliverables

Deliver a reproducible FastAPI demo, commands to build both data stores and run evaluation, a case manifest with source revisions, and a results table. Include one walkthrough that connects a request to the chosen tool, its evidence, and the final answer.
