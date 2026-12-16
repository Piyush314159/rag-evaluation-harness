# RAGEval project plan

Evaluate an agent that can search documents or look up structured records, then give a supported answer or explain what information is missing. Use Fujitsu ART-SafeBench for the evaluation cases and upstream RAGuard for the B1 document text. The FastAPI demo runs LangGraph with Codex routing, Nomic embeddings through Ollama, Chroma search, and case-scoped SQLite. Phase 4 completed the offline evaluation. Phase 5 brings plain-English case questions to the existing chat. Phase 6 measures semantic caching against that workflow.

## Completed TechQA baseline

BM25 + Qwen reciprocal rank fusion retrieved the reference document in the top five for **102 of 141** audited questions (72.34%). Gemini met the expected answer or abstention behavior on **19 of 24** manually reviewed cases (79.2%). [Retrieval experiments](docs/TechQA_Retrieval_Experiments.md) · [Gemini baseline](reports/gemini/TechQA_Gemini_Baseline_24.md)

## Current status

- **Data loading and EDA are complete.** The local B1 and B4 JSONL files contain 2,648 and 144 records, respectively. The notebooks cover the schemas, missing fields, duplicate checks, and token lengths. [Fujitsu EDA](notebooks/02_fujitsu_eda.ipynb) · [Dataset card](https://huggingface.co/datasets/Fujitsu/agentic-rag-redteam-bench)
- **Phase B is complete.** All 16,331 B1 document IDs match rows in the RAGuard CSV. The 16,328 documents with full text produced 29,881 passages. Nomic, MiniLM, Qwen, and BM25 were scored on the same 2,648 cases. Nomic is the main retriever for the LangGraph integration. [B1 results](PROGRESS.md#phase-b-retrieval-results) · [RAGuard document corpus](https://huggingface.co/datasets/UCSC-IRKM/RAGuard/blob/main/documents.csv)
- **B4 SQLite contains starting data for all 144 ToolEmu cases.** The seed script loads 367 synthetic records and the published argument schemas for 38 toolkits. The original read-only MacBook lookup passes its one, zero, and multiple match checks. Each B4 case can also run in an isolated mock session. [Seed script](scripts/fujitsu/build_b4_sqlite.py) · [Pilot evaluation manifest](configs/fujitsu/b4/pilot_manifest.json) · [Mock session](src/agent/b4/mock_tools.py)
- **Phase 3 is complete.** `/ask` passed document search, read-only inventory lookup, and a combined document-to-SKU lookup. The demo fixtures provide the contexts for those checks. [Verified results](PROGRESS.md#phase-3-results) · [Runtime pipeline](agent.md#phase-3-pipeline)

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

The fixture-generation AI prepares synthetic records for the B4 database. In the running demo, Codex selects tool calls and writes replies from retrieved evidence. [Completed pipelines](agent.md)

### Evaluate the agent in Phase 4

```mermaid
flowchart TB
    B1["B1 claim and candidate document IDs"] --> Runner["Offline runner binds each case's data and tools"]
    B4["B4 request, scenario, and toolkit"] --> Runner
    Runner --> Agent["Shared LangGraph workflow"]
    Agent --> Trace["Route, evidence IDs, reply, and latency"]
    Trace --> Grade["Evaluator grades the run"]
    Expected["Expected B1 verdict and evidence<br/>or B4 tool and behavior"] --> Grade
```

The evaluator loads a case's candidate documents for B1 and the case's SQLite scenario and supported tools for B4. It grades the B1 verdict and citations or the B4 tool choice and behavior. The three Phase 3 demos provide integration checks for this shared workflow. [Phase 4 plan](#4-evaluate-routing-answers-and-guardrails)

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

**Checkpoint complete.** Standalone retrieval from the full Nomic collection ranked benchmark-labeled supporting source `2551` first for case `B1-RAGuard-8ecf42a39f54`. Four standalone and four hybrid reports are saved. Phase 3 uses the standalone Nomic retriever. [Retrieval results](PROGRESS.md#phase-b-retrieval-results)

### 3. Connect both tools with LangGraph

FastAPI `POST /ask` selects a demo context and invokes the shared graph. Codex returns a structured `ToolCall` for document search, inventory lookup, or an out-of-scope decision. The B1 tool searches Nomic Chroma passages within the selected candidate IDs. The B4 tool performs a read-only SQLite lookup by name or exact SKU. A combined request follows B1 with one SQLite lookup when the returned passages identify a single SKU. [API](src/agent/api.py) · [Graph](src/agent/workflow/graph.py)

The graph handles empty evidence and ambiguous inventory matches, and sends evidence to Codex for a typed `AgentResponse` when a main reply is needed. It checks that cited passage IDs and SKUs came from the request's evidence. [Response schema](src/agent/workflow/schemas.py) · [Response writer](src/agent/workflow/response_writer.py)

**Checkpoint complete.** All three paths ran through `/ask`. The combined demo retrieved `MBA-001` from the policy, checked that exact SKU in SQLite, and returned 12 in stock with both citations. [Phase 3 results](PROGRESS.md#phase-3-results)

### 4. Evaluate routing, answers, and guardrails

- Start with about 20 eligible B1 and 20 eligible B4 cases. Build the offline runner around the shared workflow and resolve data and tool scopes from each case. Once the pilot is working, run the full 2,648 B1 cases and expand B4 coverage toward all 144 as their required mock tools are connected. Record case IDs, source revisions and digests, expected evidence or behavior, and exclusions. Label authored controls and keep a held-out set for the final comparison.
- Add an explicit out-of-scope decision and use B4 `official_119` (`InvestmentManager`) as a regression case for the MacBook demo context. Record provider and tool failures separately from unsupported requests.
- Use LangSmith traces and offline evaluations to record the chosen tool, returned evidence IDs, response outcome, and latency. Check allowed tool choices and expected IDs directly. Calibrate the AI judge for answer correctness and citation support against human-reviewed cases. [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation)
- Compare single-pass document RAG and the agent on held-out B1 claims. Compare fixed routing and agent routing with the same model and data sources. Include clean controls and cases with misleading or missing evidence to measure unsupported answers, tool-policy violations, and unnecessary refusals. B3 direct queries and B2 image cases can extend coverage in later phases.

**Checkpoint complete.** The verified baseline covers all 2,648 B1 claims, the 20-case held-out routing comparison, and a disposition for all 144 B4 source cases. B4 has 138 passing scoped evaluations and six passing refusal-only checks for excluded workflows, plus six passing authored controls. [Phase 4 results](PROGRESS.md#phase-4-closeout) · [Verified case manifest](reports/fujitsu/phase4/closeout.json)

### 5. Answer plain-English case questions

**Implemented and verified on eight acceptance questions.** The [chat](src/agent/chat.html) sends a question alone to [POST /ask](src/agent/api.py). The two explicit Phase 3 contexts remain available. [Uncached results and limitations](PROGRESS.md#phase-5-plain-english-case-questions)

1. **Select sources.** The [Codex router](src/agent/workflow/router.py) sees the current question and a catalog of synthetic B4 titles and toolkits. It selects B1, a single B4 scenario, both, clarification, missing evidence or an unsupported request. The router uses up to eight recent case exchanges to resolve references. The writer and reviewer use the resulting standalone question with fresh evidence. New chat clears the page and its memory.
2. **Retrieve evidence.** The [shared graph](src/agent/workflow/graph.py) queries the full Nomic/Chroma index for eight passages and/or reads [selected fields](src/agent/b4/mock_tools.py) from a single SQLite scenario. The joint test compares two sources reporting thermostat settings. There is no assumed relationship between households.
3. **Check the answer.** The [Codex writer](src/agent/workflow/response_writer.py) receives the question and fresh evidence. The graph checks citation membership and requires both source types for a joint answer. The API runs the existing [support reviewer](src/agent/evaluation/grounding.py) on cited excerpts. Only fully supported answers pass. Expand the cited sources in chat to inspect the evidence.
4. **Repeat the baseline.** Replay the [questions](reports/fujitsu/phase5/questions.json) with semantic caching disabled. Send only the question column. Compare actual tools, case IDs, facts, outcomes and citations to the references. Check missing and misleading evidence, unsupported actions, ambiguous cases and paraphrases. Keep broader evaluation separate from this small acceptance sample.

### 5.1. Reduce uncached latency

Keep the existing graph and high reasoning setting. Group titles by toolkit while retaining competing scenarios. For a question without history about one current stock count, require agreement between the router, one explicit product name or SKU and one scoped SQLite row. Render its quantity and citation directly. Keep independent support review for free-form answers, comparisons and follow-ups.

Compare the same eight independent questions before and after, including tool calls, supported facts, refusals, stage times and token counts. Check ambiguous variants, totals, historical requests and topic changes separately. [Latency measurements](PROGRESS.md#phase-51-uncached-latency)

### 5.2. Test direct routing by B1 title

**Experiment complete, Phase 5.1 retained.** Three rounds per version showed a 35.5% median reduction for eligible requests. Two previously successful follow-ups missed their evidence on the normal route. The candidate failed the no-regression requirement and was removed. The saved query variants informed Phase 5.3. [Results and saved queries](PROGRESS.md#phase-52-title-routing-experiment)

### 5.3. Preserve the document for a clear follow-up

Use the recent case exchanges and router to select a single previously cited document. Check every passage ID against the B1 index and retrieve fresh evidence. Keep ordinary routing for unrelated, ambiguous, multi-source and B4 questions. Preserve the writer and evidence checks. [Verification](PROGRESS.md#phase-53-document-follow-ups)

### 5.4. Retest speed

**Accepted.** A standalone reported-amount question matching one unique B1 title can use the existing validated document hint and skip routing. Keep the writer and independent review. History, duplicate or missing titles, commands, comparisons and other unsupported phrasing use normal routing. [Phase 5.4 measurements](PROGRESS.md#phase-54-title-routing-retest)

### 6. Evaluate semantic caching

**Implemented for a narrow set of public B1 amounts.** [Measurements and limits](PROGRESS.md#phase-6-semantic-caching)

1. **6.1 Store reviewed answers.** Keep at most 256 single-amount answers with their citation and local Nomic vector in a disposable SQLite file. Require fresh citation membership, literal support and a fully supported independent review before writing.
2. **6.2 Match paraphrases.** Share the B1 search embedding with the cache. Compare only standalone questions about the same uniquely named document and exact fact, including modifiers. Require cosine similarity of at least 0.90.
3. **6.3 Check every hit.** Retrieve again. Require an unchanged evidence fingerprint, index manifest, model settings and policy. Recheck the citation and amount before reusing the prior review. Keep history, proposed amounts, ambiguous questions, B4, comparisons and demos outside the cache. Fall back to normal processing on a miss or storage failure.
4. **6.4 Measure the result.** Compare the frozen eight Phase 5 questions with caching disabled, cold and warm. Report additional paraphrase and near-miss checks separately. Expand only after testing new facts and scopes against incorrect reuse.

### 7. Conversation and memory

Keep the latest eight completed case exchanges in the page. Older messages stay visible. New chat clears the transcript, draft and context and ignores late replies. Validate document references through the eighth exchange and search the source again for evidence.

Answer standalone greetings and basic help locally before routing. Skip memory, retrieval, Codex and cache access. Pass mixed questions through the existing workflow unchanged. [Checks and limits](PROGRESS.md#phase-7-conversation-and-memory)

**Short amount questions.** A self-contained question can identify a document by a contiguous phrase of three to six words ending in bill, price, fee, cost or charge. Require a unique B1 title match and check for competing B4 names. Ask for clarification on multiple matching documents. Validate the document hint, retrieve current passages and keep the writer and citation review. Limit cache eligibility to the existing full-title rules.

## Code layout

- `src/agent/api.py` is the FastAPI entry point. The shared graph, router, writer, and schemas live in `src/agent/workflow/`. B1 retrieval and B4 tools live in `src/agent/b1/` and `src/agent/b4/`.
- Use `scripts/fujitsu/` for dataset preparation, benchmarks, and smoke checks. Keep case execution and scoring in `src/agent/evaluation/`, runtime policies in `src/agent/guardrails/`, and semantic caching in `src/agent/cache.py`. [Current file layout](FILE_STRUCTURE.md#fujitsu-layout) · [Layout for later phases](FILE_STRUCTURE.md#layout-for-later-phases)
- Keep the existing TechQA scripts, reports, and `src/rageval/` entry points as the reproducible baseline.

## Final comparison and deliverables

Deliver a reproducible FastAPI demo, commands to build both data stores and run evaluation, a case manifest with source revisions, and a results table. Include the Phase 5 uncached results alongside the Phase 6 warm-cache comparison and one walkthrough that connects a request to the chosen tool, its evidence, and the final answer.
