# Fujitsu B1 and B4 pipelines

## Phase A · Build B4 SQLite and verify the mock tools

```mermaid
flowchart TB
    subgraph Build["1. Build the SQLite database"]
        Source["Fujitsu B4 JSONL<br/>144 requests and grading rubrics"]
        Fixtures["fixtures.jsonl<br/>367 synthetic starting records"]
        Contracts["tool_contracts.json<br/>Tool actions and argument types"]

        Source --> Loader["cases.py<br/>Loads records by source ID"]
        Fixtures --> Loader
        Loader --> Seed["seed.py<br/>Matches cases to fixtures and validates coverage"]
        Contracts --> Seed
        CLI["build_b4_sqlite.py<br/>Terminal command"] -.->|Runs| Seed
        Seed --> DB[("mock.sqlite3<br/>Cases, mock records, and tool contracts")]
    end

    subgraph Verify["2. Verify the tools with real SQLite queries"]
        DB --> Session["mock_tools.py<br/>Opens a fresh SQLite copy for one case"]
        Session --> Calls["Direct tool calls<br/>Search records or simulate an action"]
        Calls --> Trace["Tool results, call trace,<br/>and before-and-after state"]
        Trace --> Ready["evaluation_input()<br/>Packages the trace with the case rubric"]

        DB --> Inventory["inventory.py<br/>Read-only MacBook lookup"]
        Manifest["pilot_manifest.json<br/>Expected matches"] --> Pilot["MacBook pilot checks"]
        Inventory --> Pilot
        Pilot --> Matches["Verified zero, one, and multiple matches"]
    end
```

**Phase A checkpoint.** All 144 cases load their own mock records, and the direct tool checks pass. Phase 3 uses the read-only MacBook tool to verify routing and clarification through the agent.

## Phase B · B1 document retrieval

```mermaid
flowchart TB
    subgraph Build["Build the indexes once"]
        A["RAGuard CSV · 16,328 documents with text"]
        A --> B["29,881 passages<br/>224-token target · 32-token overlap"]
        B --> C[("Nomic Chroma collection · 768D")]
        C -->|Reuse the same passage text and IDs| D[("MiniLM · 384D and Qwen · 1024D<br/>Separate Chroma collections")]
    end

    subgraph Evaluate["Retrieve and score each case"]
        E["B1 JSONL · 2,648 claims"] --> F["Search within the case's candidate document IDs"]
        F --> G["Individual runs<br/>Nomic, MiniLM, Qwen, BM25"]
        F --> H["Hybrid runs<br/>BM25 + Nomic or Nomic + Qwen"]
        H --> I["Fuse each pair by source ID using RRF"]
        I --> J["Optional MiniLM cross-encoder<br/>Rerank the top five fused sources"]
        G --> K["Ranked source IDs"]
        I -->|Fusion-only runs| K
        J --> K
        K --> L["Score supporting-at-1, misleading-at-1,<br/>empty results, and retrieval time"]
        E -.->|Benchmark labels| L
    end

    C --> F
    D --> F
```

**Phase B checkpoint.** The full Nomic index returned a known benchmark source in a fresh process. Four standalone and four hybrid configurations were evaluated on the same 2,648 cases. [Results](PROGRESS.md#phase-b-retrieval-results) · [Build and evaluation commands](Readme.md#fujitsu-b1-retrieval)

## Phase 3 pipeline

```mermaid
flowchart TD
    Request["POST /ask<br/>question + context_id"] --> API["api.py<br/>Select the graph for this context"]
    API --> Start["graph.py<br/>Put the question in graph state"]
    Start --> Router["router.py<br/>Send the question and routing instructions to Codex"]
    Router --> Decision{"Codex returns a ToolCall<br/>Python validates the selected tool"}

    Decision -->|search_documents| Docs["b1/tools.py + b1/retrieval.py<br/>Ollama embeds the question with Nomic<br/>Chroma returns up to 3 passages from candidate documents"]
    Decision -->|inventory_lookup| Stock["b4/inventory.py<br/>Read matching rows from SQLite<br/>by product name or exact SKU"]

    Docs --> FollowUp{"Inventory follow-up?"}
    FollowUp -->|No| Finalize
    FollowUp -->|Yes| Extract{"graph.py<br/>One unique SKU in the passages?"}
    Extract -->|One SKU| Stock
    Extract -->|Zero or multiple SKUs| Finalize
    Stock -->|Keep any passages and the inventory rows| Finalize["graph.py<br/>Check the evidence"]

    Finalize -->|Multiple matches by product name| Clarify["Ask which product the user means"]
    Finalize -->|Evidence missing| Abstain["Return insufficient evidence"]
    Finalize -->|Evidence ready| Writer["response_writer.py<br/>Send the question and evidence to Codex"]
    Writer --> Cite["graph.py<br/>Check citation IDs against the evidence"]
    Cite -->|Citations pass| Reply["api.py returns JSON<br/>outcome, message, citations"]
    Cite -->|Citations fail| Abstain
    Clarify --> Reply
    Abstain --> Reply
```

**Phase 3 checkpoint.** B1-only, B4-only, and combined requests passed through `/ask`. The combined path found SKU `MBA-001` in the synthetic onboarding policy, retrieved 12 units from SQLite, and cited both the passage and inventory record. [Verified results](PROGRESS.md#phase-3-results) · [Run the local demo](Readme.md#serve-the-fujitsu-agent-locally)

The workflow code lives in `src/agent/workflow`, and `agent.api:app` selects the data scope. `standalone` opens one B1 candidate set and the B4 MacBook scenario. `combined` opens the policy collection and the same inventory scenario. The benchmark runner sets the scope separately for each case. [Workflow code](src/agent/workflow) · [API](src/agent/api.py) · [File layout](FILE_STRUCTURE.md#fujitsu-layout)
