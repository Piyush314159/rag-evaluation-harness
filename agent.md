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

**Phase A checkpoint.** All 144 cases load their own mock records, and the direct tool checks pass. Running a case through the LLM and grading its response are the next B4 milestones.

## Phase B · B1 document retrieval

```mermaid
flowchart TB
    subgraph Build["Build the indexes"]
        CSV["RAGuard documents.csv<br/>16,328 documents with text"]
        CSV --> Split["Split into 29,881 passages<br/>224-token target, 32-token overlap"]
        Split --> Nomic[("Nomic v1.5 · 768D<br/>Main Chroma collection")]
        Nomic -->|Reuse passage text and IDs| MiniLM[("MiniLM L6 v2 · 384D<br/>Chroma collection")]
        Nomic -->|Reuse passage text and IDs| Qwen[("Qwen3 Embedding 0.6B · 1024D<br/>Chroma collection")]
    end

    subgraph Search["Retrieve and score"]
        B1["Fujitsu B1 JSONL<br/>2,648 claims"]
        B1 --> Scope["Use the claim as the query<br/>Limit search to its candidate document IDs"]
        Scope --> Dense["Dense search<br/>Embed the claim with the collection's model"]
        Scope --> BM25["BM25 keyword search"]
        Dense --> Results["Ranked passages with source IDs"]
        BM25 --> Results
        Results --> Score["Score the first source<br/>Supporting, misleading, unrelated, or no result"]
        B1 -.->|Benchmark labels| Score
    end

    Nomic --> Dense
    MiniLM --> Dense
    Qwen --> Dense
    Nomic -->|Stored passage text| BM25
```

**Phase B checkpoint.** The full Nomic index returned a known benchmark source in a fresh process. All four retrieval methods were evaluated on the same 2,648 cases. [Results](PROGRESS.md#phase-b-retrieval-results) · [Build and evaluation commands](Readme.md#fujitsu-b1-retrieval)

## Next phase · Connect B1 and B4 through LangGraph

```mermaid
flowchart LR
    Request["User request"] --> Agent["LangGraph agent<br/>Selects one or both tools"]
    Agent --> B1["B1 document search<br/>Nomic + Chroma"]
    Agent --> B4["B4 record lookup<br/>Case-scoped SQLite"]
    B1 --> Response["Use the returned evidence<br/>Answer, clarify, or report insufficient evidence"]
    B4 --> Response
```

The planned checks cover document-only, SQLite-only, and combined requests. In the combined check, the agent finds an approved laptop SKU in a document and uses it to check availability in SQLite. [Implementation plan](PLAN.md#3-connect-both-tools-with-langgraph)
