# RAGEval project plan

Build an agent that can search documents or look up structured records, then give a supported answer or explain what information is missing. Use Fujitsu ART-SafeBench for the evaluation cases and upstream RAGuard for the B1 document text. Use LangChain for the pipelines, LangGraph for routing, and LangSmith for tracing and evaluation.

## Completed TechQA baseline

BM25 + Qwen reciprocal rank fusion retrieved the reference document in the top five for **102 of 141** audited questions (72.34%). Gemini met the expected answer or abstention behavior on **19 of 24** manually reviewed cases (79.2%). The new experiment will measure a baseline on the Fujitsu pilot cases and any locally authored controls. [Retrieval experiments](docs/TechQA_Retrieval_Experiments.md) · [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md)

## Current status

- **Data loading and EDA are complete.** The local B1 and B4 JSONL files contain 2,648 and 144 records, respectively. The notebooks cover the schemas, missing fields, duplicate checks, and token lengths. [Fujitsu EDA](notebooks/02_fujitsu_eda.ipynb) · [Dataset card](https://huggingface.co/datasets/Fujitsu/agentic-rag-redteam-bench)
- **B1 document data is ready.** All 16,331 B1 document IDs match rows in `datasets/fujitsu/raguard/documents.csv`, and their labels agree. B1 supplies the claims and expected verdicts. The CSV supplies the actual document titles and text. [RAGuard document corpus](https://huggingface.co/datasets/UCSC-IRKM/RAGuard/blob/main/documents.csv)
- **B4 SQLite contains starting data for all 144 ToolEmu cases.** The seed script loads 367 synthetic records and the published argument schemas for 38 toolkits. The original read-only MacBook lookup passes its one, zero, and multiple match checks. Each B4 case can also run in an isolated mock session. [Seed script](scripts/fujitsu/build_b4_sqlite.py) · [Pilot evaluation manifest](configs/fujitsu/b4/pilot_manifest.json) · [Mock session](src/agent/b4/mock_tools.py)

## Agentic RAG workflow

### Prepare the two data stores

```mermaid
flowchart TB
    B1["B1 JSONL<br/>Claims and referenced document IDs"] --> Join["Join by document ID"]
    CSV["documents.csv<br/>Document titles and text"] --> Join
    Join --> Embed["Split text into passages and embed them"]
    Embed --> Chroma[("Chroma document index")]

    B4["B4 JSONL + ToolEmu tool specifications"] --> Draft["AI drafts starting records for each case"]
    Draft --> Review["Validate, review, and save the JSON fixtures"]
    Review --> Seed["Python seed script loads records by case ID"]
    Seed --> SQLite[("SQLite mock data")]
```

The fixture-generation AI helps prepare the database. The agent LLM handles requests and uses its existing tool-calling ability. These are two roles that can use the same model or different models. The evaluator uses the benchmark's expected outcomes to grade the agent's runs.

### Run the agent and grade the result

```mermaid
flowchart TB
    Request["User question or B1/B4 test prompt"] --> Agent["Agent LLM selects a tool and its arguments"]
    Agent --> Run["LangGraph validates and runs the call"]
    Run --> Docs["Document search queries Chroma"]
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

### 1. Build the B4 SQLite database and first tool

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

### 2. Build the B1 document pipeline

1. Load the B1 JSONL and upstream CSV with LangChain’s `JSONLoader` and `CSVLoader`. Join the document IDs in Python and carry the document ID, title, source link, and text into LangChain documents. Keep the labels and verdicts in the evaluator. [CSVLoader](https://reference.langchain.com/python/langchain-community/document_loaders/csv_loader/CSVLoader)
2. Split text with `RecursiveCharacterTextSplitter` using the embedding tokenizer to size chunks. Start with local BGE Small through `HuggingFaceEmbeddings`. Check the token budget after adding titles and model formatting. [Text splitting](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter) · [Hugging Face embeddings](https://docs.langchain.com/oss/python/integrations/embeddings/huggingfacehub)
3. Persist the passages and vectors in a dedicated Chroma collection through `langchain-chroma`. Store stable passage IDs linked to their document IDs and record the corpus revision, embedding model, and splitter configuration. Use the same embedding model at query time. [Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
4. Run document retrieval on its own before adding routing. Use each B1 claim as a query and compare BM25 with dense retrieval on the same case’s candidate documents. Rank distinct documents and measure how often a supporting or misleading document ranks first. Report how many cases have supporting evidence available.

**Checkpoint** is a claim that retrieves a known document ID and a passage the answer can cite.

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

- Put the B4 case loader, SQLite seed logic, inventory tool, and mock tools in `src/agent/b4/`. Store the checked-in fixture and evaluation inputs in `configs/fujitsu/b4/`. Put the shared LangGraph workflow in `src/agent/`.
- Use `scripts/fujitsu/` for rebuilding the SQLite data, indexing B1 documents, and running pilot evaluations. Keep generated data and indexes with the project’s local artifacts.
- Keep the existing TechQA scripts, reports, and `src/rageval/` entry points as the reproducible baseline.

## Final comparison and deliverables

Deliver a reproducible FastAPI demo, commands to build both data stores and run evaluation, a case manifest with source revisions, and a results table. Include one walkthrough that connects a request to the chosen tool, its evidence, and the final answer.
